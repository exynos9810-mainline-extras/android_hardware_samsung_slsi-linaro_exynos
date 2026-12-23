/*
 * SPDX-FileCopyrightText: The LineageOS Project
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * GrallocWrapper on top of libui.
 *
 * The prebuilt Exynos camera HAL talks to gralloc through the small
 * GrallocWrapper::Mapper/Allocator ABI, whose public types are the HIDL
 * mapper@2.0 ones. The stock implementations insist on an in-process HIDL
 * mapper, which does not exist on a device whose graphics stack is
 * minigbm (AIDL allocator and stable-C mapper). libui already knows how to
 * reach every gralloc generation, so this implementation keeps the ABI and
 * forwards to GraphicBufferMapper/GraphicBufferAllocator.
 *
 * A buffer descriptor is private to this library; it carries the
 * IMapper::BufferDescriptorInfo fields from createDescriptor() to
 * Allocator::allocate().
 */

#define LOG_TAG "GrallocWrapperUi"

#include <android-base/unique_fd.h>
#include <errno.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <map>
#include <string.h>
#include <mutex>

#include <log/log.h>
#include <cutils/native_handle.h>
#include <ui/GraphicBufferAllocator.h>
#include <ui/GraphicBufferMapper.h>
#include <ui/Rect.h>

#include "GrallocWrapper.h"

namespace android {

namespace GrallocWrapper {

namespace {

constexpr Error kTransactionError = Error::NO_RESOURCES;

// BufferDescriptor layout: width, height, layerCount, format, usage lo/hi.
enum { kWidth, kHeight, kLayers, kFormat, kUsageLo, kUsageHi, kWords };

Error toError(status_t status)
{
    switch (status) {
    case OK:
        return Error::NONE;
    case BAD_VALUE:
        return Error::BAD_VALUE;
    case NO_MEMORY:
        return Error::NO_RESOURCES;
    default:
        return Error::UNSUPPORTED;
    }
}

/*
 * The Exynos camera HAL (and the stock iris stack) builds and consumes
 * buffers in the Mali gralloc3 private_handle_t layout and never goes
 * through the platform allocator, so handles it hands back to lock() are
 * not minigbm handles. Recognise that layout and map the dma-buf directly.
 */
constexpr int kSamsungMagic = 0x3141592;
constexpr size_t kSamsungMagicOffset = 0x20;
constexpr size_t kSamsungFlagsOffset = 0x24;
/* minigbm gives its handles this layout too and marks them: they are lockable through libui */
constexpr uint32_t kSamsungFlagPlatform = 1u << 31;
constexpr size_t kSamsungSizeOffset = 0x88;
constexpr size_t kSamsungMinBytes = kSamsungSizeOffset + sizeof(int);

struct Mapping {
    void* base;
    size_t size;
    int fd;
};

std::mutex sMappingsLock;
std::map<buffer_handle_t, Mapping> sMappings;

bool isSamsungHandle(buffer_handle_t handle)
{
    if (handle == nullptr || handle->version != sizeof(native_handle_t) ||
            handle->numFds < 1 || handle->numInts < 0 ||
            sizeof(native_handle_t) + (handle->numFds + handle->numInts) * sizeof(int) <
                    kSamsungMinBytes) {
        return false;
    }
    const char* raw = reinterpret_cast<const char*>(handle);
    return *reinterpret_cast<const int*>(raw + kSamsungMagicOffset) == kSamsungMagic &&
            !(*reinterpret_cast<const uint32_t*>(raw + kSamsungFlagsOffset) & kSamsungFlagPlatform);
}

void syncBuffer(int fd, uint64_t flags)
{
    struct dma_buf_sync sync = { .flags = flags };
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync);
}

Error lockSamsung(buffer_handle_t handle, uint64_t usage, int acquireFence, void** outData)
{
    base::unique_fd fence(acquireFence);
    const char* raw = reinterpret_cast<const char*>(handle);
    int size = *reinterpret_cast<const int*>(raw + kSamsungSizeOffset);
    int fd = handle->data[0];

    if (size <= 0 || fd < 0) {
        return Error::BAD_BUFFER;
    }

    std::lock_guard<std::mutex> guard(sMappingsLock);
    auto it = sMappings.find(handle);
    if (it == sMappings.end()) {
        void* base = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED && errno == EPERM) {
            /*
             * A protected (secure camera) buffer has no CPU mapping at all.
             * The HAL locks it anyway and only hands the fd to the drivers,
             * so the lock succeeds without an address.
             */
            *outData = nullptr;
            return Error::NONE;
        }
        if (base == MAP_FAILED) {
            ALOGE("mmap of buffer %p failed: %s", handle, strerror(errno));
            return Error::NO_RESOURCES;
        }
        it = sMappings.emplace(handle, Mapping{base, static_cast<size_t>(size), fd}).first;
    }

    uint64_t sync = DMA_BUF_SYNC_START | ((usage & 0xf) ? DMA_BUF_SYNC_READ : 0) |
            ((usage & 0xf0) ? DMA_BUF_SYNC_WRITE : 0);
    syncBuffer(it->second.fd, sync);
    *outData = it->second.base;
    return Error::NONE;
}

bool unlockSamsung(buffer_handle_t handle)
{
    std::lock_guard<std::mutex> guard(sMappingsLock);
    auto it = sMappings.find(handle);
    if (it == sMappings.end()) {
        return false;
    }
    syncBuffer(it->second.fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE);
    munmap(it->second.base, it->second.size);
    sMappings.erase(it);
    return true;
}

Rect toRect(const IMapper::Rect& r)
{
    return Rect(r.left, r.top, r.left + r.width, r.top + r.height);
}

} // namespace

Mapper::Mapper()
{
    // libui picks the gralloc generation that the device provides. Touch the
    // singleton now so that a missing mapper shows up at construction.
    GraphicBufferMapper::get();
}

Error Mapper::createDescriptor(
        const IMapper::BufferDescriptorInfo& descriptorInfo,
        BufferDescriptor* outDescriptor) const
{
    if (descriptorInfo.width == 0 || descriptorInfo.height == 0 ||
            descriptorInfo.layerCount == 0) {
        return Error::BAD_VALUE;
    }

    outDescriptor->resize(kWords);
    (*outDescriptor)[kWidth] = descriptorInfo.width;
    (*outDescriptor)[kHeight] = descriptorInfo.height;
    (*outDescriptor)[kLayers] = descriptorInfo.layerCount;
    (*outDescriptor)[kFormat] = static_cast<uint32_t>(descriptorInfo.format);
    (*outDescriptor)[kUsageLo] = static_cast<uint32_t>(descriptorInfo.usage);
    (*outDescriptor)[kUsageHi] = static_cast<uint32_t>(descriptorInfo.usage >> 32);
    return Error::NONE;
}

Error Mapper::importBuffer(const hardware::hidl_handle& rawHandle,
        buffer_handle_t* outBufferHandle) const
{
    if (rawHandle.getNativeHandle() == nullptr) {
        return Error::BAD_BUFFER;
    }

    return toError(GraphicBufferMapper::get().importBufferNoValidate(
            rawHandle.getNativeHandle(), outBufferHandle));
}

void Mapper::freeBuffer(buffer_handle_t bufferHandle) const
{
    status_t status = GraphicBufferMapper::get().freeBuffer(bufferHandle);
    if (status != OK) {
        ALOGE("freeBuffer(%p) failed with %d", bufferHandle, status);
    }
}

Error Mapper::lock(buffer_handle_t bufferHandle, uint64_t usage,
        const IMapper::Rect& accessRegion,
        int acquireFence, void** outData) const
{
    if (isSamsungHandle(bufferHandle)) {
        return lockSamsung(bufferHandle, usage, acquireFence, outData);
    }

    // ownership of acquireFence is transferred even on errors
    auto result = GraphicBufferMapper::get().lock(bufferHandle, usage,
            toRect(accessRegion), base::unique_fd(acquireFence));
    if (!result.has_value()) {
        ALOGE("lock(%p) failed with %d", bufferHandle, result.asStatus());
        return toError(result.asStatus());
    }

    *outData = result.value().address;
    return Error::NONE;
}

Error Mapper::lock(buffer_handle_t bufferHandle, uint64_t usage,
        const IMapper::Rect& accessRegion,
        int acquireFence, YCbCrLayout* outLayout) const
{
    if (isSamsungHandle(bufferHandle)) {
        if (acquireFence >= 0) ::close(acquireFence);
        ALOGE("lockYCbCr(%p): not supported on camera-private buffers", bufferHandle);
        return Error::UNSUPPORTED;
    }

    auto result = GraphicBufferMapper::get().lockYCbCr(bufferHandle, usage,
            toRect(accessRegion), base::unique_fd(acquireFence));
    if (!result.has_value()) {
        ALOGE("lockYCbCr(%p) failed with %d", bufferHandle, result.asStatus());
        return toError(result.asStatus());
    }

    const android_ycbcr& ycbcr = result.value();
    outLayout->y = ycbcr.y;
    outLayout->cb = ycbcr.cb;
    outLayout->cr = ycbcr.cr;
    outLayout->yStride = static_cast<uint32_t>(ycbcr.ystride);
    outLayout->cStride = static_cast<uint32_t>(ycbcr.cstride);
    outLayout->chromaStep = static_cast<uint32_t>(ycbcr.chroma_step);
    return Error::NONE;
}

int Mapper::unlock(buffer_handle_t bufferHandle) const
{
    // a protected buffer was locked without a mapping: nothing to undo
    if (unlockSamsung(bufferHandle) || isSamsungHandle(bufferHandle)) {
        return -1;
    }

    base::unique_fd fence;
    status_t status = GraphicBufferMapper::get().unlock(bufferHandle, &fence);
    if (status != OK) {
        ALOGE("unlock(%p) failed with %d", bufferHandle, status);
        return -1;
    }

    return fence.release();
}

Allocator::Allocator(const Mapper& mapper)
    : mMapper(mapper)
{
}

std::string Allocator::dumpDebugInfo() const
{
    std::string debugInfo;
    GraphicBufferAllocator::get().dump(debugInfo, false);
    return debugInfo;
}

Error Allocator::allocate(BufferDescriptor descriptor, uint32_t count,
        uint32_t* outStride, buffer_handle_t* outBufferHandles) const
{
    if (descriptor.size() != kWords || count == 0) {
        return Error::BAD_DESCRIPTOR;
    }

    const uint64_t usage = static_cast<uint64_t>(descriptor[kUsageLo]) |
            (static_cast<uint64_t>(descriptor[kUsageHi]) << 32);

    for (uint32_t i = 0; i < count; i++) {
        uint32_t stride = 0;
        // the returned handle is already imported
        status_t status = GraphicBufferAllocator::get().allocate(
                descriptor[kWidth], descriptor[kHeight],
                static_cast<::android::PixelFormat>(descriptor[kFormat]),
                descriptor[kLayers], usage, &outBufferHandles[i], &stride,
                "GrallocWrapper");
        if (status != OK) {
            for (uint32_t j = 0; j < i; j++) {
                GraphicBufferAllocator::get().free(outBufferHandles[j]);
                outBufferHandles[j] = nullptr;
            }
            return toError(status);
        }
        *outStride = stride;
    }

    return Error::NONE;
}

} // namespace GrallocWrapper

} // namespace android
