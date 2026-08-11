/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "camera_runner.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <unordered_map>
#include <utility>
#include <fcntl.h>
#include <gbm.h>
#include <EGL/eglext.h>

#ifdef __cpp_lib_latch
#include <latch>
using latch = std::latch;
#else
#include "latch.hpp"
using latch = Latch;
#endif

#include <libcamera/control_ids.h>
#include <libcamera/property_ids.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

using steady_clock = std::chrono::steady_clock;
using namespace std::literals::chrono_literals;

static double approxRollingAverage(double avg, double new_sample) {
    avg -= avg / 50;
    avg += new_sample / 50;

    return avg;
}


static std::string findDmaHeap() {
    for (const auto& heap : {"/dev/dma_heap/linux,cma", "/dev/dma_heap/system"}) {
        int fd = open(heap, O_RDWR, 0);
        if (fd >= 0) {
            close(fd);
            return heap;
        }
    }
    return "/dev/dma_heap/system";
}

CameraRunner::CameraRunner(int width, int height, int rotation,
                           std::shared_ptr<libcamera::Camera> cam)
    : m_camera(std::move(cam)), m_width(width), m_height(height),
      grabber(m_camera, m_width, m_height, rotation),
      m_thresholder(m_width, m_height, grabber.model()),
      allocer(findDmaHeap()) {

    grabber.setOnData(
        [&](libcamera::Request *request) { camera_queue.push(request); });

    // Allocate output DMA-BUF fds for the GL thresholder.
    // Adreno cannot import /dev/dma_heap/system buffers via EGL DMA-BUF.
    // Use GBM (GPU-accessible) allocation instead; fall back to DMA heap for RPi.
    {
        auto *gbm = m_thresholder.gbmDevice();
        bool gbm_ok = false;
        if (gbm) {
            // Try RENDERING|LINEAR first, then RENDERING alone
            const uint32_t flag_sets[] = {
                GBM_BO_USE_RENDERING | GBM_BO_USE_LINEAR,
                GBM_BO_USE_RENDERING,
            };
            for (auto flags : flag_sets) {
                if (gbm_ok) break;
                std::vector<int> gbm_fds;
                bool ok = true;
                for (int i = 0; i < 3 && ok; i++) {
                    auto *bo = gbm_bo_create(gbm, (uint32_t)m_width, (uint32_t)m_height,
                                             GBM_FORMAT_ABGR8888, flags);
                    if (!bo) { ok = false; break; }
                    int fd = gbm_bo_get_fd(bo);
                    // The DRM PRIME fd holds an independent reference; BO handle can be released
                    gbm_bo_destroy(bo);
                    if (fd < 0) { ok = false; break; }
                    gbm_fds.push_back(fd);
                }
                if (ok && gbm_fds.size() == 3) {
                    fds = {gbm_fds[0], gbm_fds[1], gbm_fds[2]};
                    gbm_ok = true;
                    std::fprintf(stderr, "CameraRunner: GBM buffer allocation OK (flags=0x%x)\n", flags);
                } else {
                    for (auto f : gbm_fds) close(f);
                }
            }
        }
        if (!gbm_ok) {
            std::fprintf(stderr, "CameraRunner: GBM allocation failed, falling back to DMA heap\n");
            fds = {allocer.alloc_buf_fd(m_width * m_height * 4),
                   allocer.alloc_buf_fd(m_width * m_height * 4),
                   allocer.alloc_buf_fd(m_width * m_height * 4)};
        }
    }

    // Allocate a GBM-backed input buffer for copying camera frames into.
    // libcamera simple-pipeline allocates from /dev/dma_heap/system which
    // Adreno cannot import via EGL DMA-BUF; CPU-copy into this GPU buffer.
    {
        auto *gbm = m_thresholder.gbmDevice();
        if (gbm) {
            m_gbm_input_bo = gbm_bo_create(gbm, (uint32_t)m_width, (uint32_t)m_height,
                                           GBM_FORMAT_ABGR8888,
                                           GBM_BO_USE_RENDERING | GBM_BO_USE_LINEAR);
            if (!m_gbm_input_bo) {
                m_gbm_input_bo = gbm_bo_create(gbm, (uint32_t)m_width, (uint32_t)m_height,
                                               GBM_FORMAT_ABGR8888, GBM_BO_USE_RENDERING);
            }
            if (m_gbm_input_bo) {
                uint32_t stride_out = 0;
                void *map_data = nullptr;
                m_gbm_input_ptr = gbm_bo_map(m_gbm_input_bo, 0, 0,
                                             m_width, m_height,
                                             GBM_BO_TRANSFER_WRITE,
                                             &stride_out, &map_data);
                m_gbm_map_data = map_data;
                if (!m_gbm_input_ptr || m_gbm_input_ptr == MAP_FAILED) {
                    m_gbm_input_ptr = nullptr;
                }
                m_gbm_input_fd = gbm_bo_get_fd(m_gbm_input_bo);
                std::fprintf(stderr,
                    "CameraRunner: GBM input buffer OK (ptr=%p fd=%d)\n",
                    m_gbm_input_ptr, m_gbm_input_fd);
            }
        }
    }
}

CameraRunner::~CameraRunner() {
    if (m_gbm_input_bo) {
        if (m_gbm_input_ptr) {
            gbm_bo_unmap(m_gbm_input_bo, m_gbm_map_data);
            m_gbm_input_ptr = nullptr;
            m_gbm_map_data = nullptr;
        }
        if (m_gbm_input_fd >= 0) { close(m_gbm_input_fd); m_gbm_input_fd = -1; }
        gbm_bo_destroy(m_gbm_input_bo);
        m_gbm_input_bo = nullptr;
    }
    for (auto i : fds) {
        close(i);
    }
}

void CameraRunner::requestShaderIdx(int idx) { m_shaderIdx = idx; }

void CameraRunner::setCopyOptions(bool copyIn, bool copyOut) {
    m_copyInput = copyIn;
    m_copyOutput = copyOut;
}

bool CameraRunner::start() {
    unsigned int stride = grabber.streamConfiguration().stride;

    latch start_frame_grabber{2};

    threshold = std::thread([&, stride]() {
        m_thresholder.start(fds);
        auto colorspace = grabber.streamConfiguration().colorSpace.value();

        double gpuTimeAvgMs = 0;

        start_frame_grabber.count_down();
        while (true) {
            // std::printf("Threshold thread!\n");
            auto request = camera_queue.pop();

            if (!request) {
                break;
            }

            auto planes = request->buffers()
                              .at(grabber.streamConfiguration().stream())
                              ->planes();

            // Simple-pipeline (Qualcomm) outputs single-plane ABGR8888;
            // RPi pipeline outputs 3-plane YUV420. Handle both.
            std::array<GlHsvThresholder::DmaBufPlaneData, 3> yuv_data;
            if (planes.size() >= 3) {
                yuv_data = {{
                    {planes[0].fd.get(), static_cast<EGLint>(planes[0].offset),
                     static_cast<EGLint>(stride)},
                    {planes[1].fd.get(), static_cast<EGLint>(planes[1].offset),
                     static_cast<EGLint>(stride / 2)},
                    {planes[2].fd.get(), static_cast<EGLint>(planes[2].offset),
                     static_cast<EGLint>(stride / 2)},
                }};
            } else {
                // Single-plane ABGR8888 (Qualcomm simple-ISP pipeline).
                // libcamera allocates frames from /dev/dma_heap/system which
                // Adreno cannot import via EGL DMA-BUF.  CPU-copy into the
                // pre-allocated GBM-backed input buffer when available.
                int input_fd = planes[0].fd.get();
                if (m_gbm_input_ptr && m_gbm_input_fd >= 0) {
                    const size_t frame_bytes = (size_t)stride * m_height;
                    void *src_ptr = mmap(nullptr, frame_bytes, PROT_READ,
                                        MAP_SHARED, planes[0].fd.get(),
                                        planes[0].offset);
                    if (src_ptr && src_ptr != MAP_FAILED) {
                        std::memcpy(m_gbm_input_ptr, src_ptr, frame_bytes);
                        munmap(src_ptr, frame_bytes);
                        input_fd = m_gbm_input_fd;
                    }
                }
                yuv_data = {{
                    {input_fd, 0, static_cast<EGLint>(stride)},
                    {input_fd, 0, static_cast<EGLint>(stride)},
                    {input_fd, 0, static_cast<EGLint>(stride)},
                }};
            }

            auto begintime = steady_clock::now();

            auto type = static_cast<ProcessType>(m_shaderIdx.load());

            // For single-plane ABGR8888 (simple pipeline), YCbCr encoding/range
            // are irrelevant; encodingFromColorspace throws on ColorSpace::Srgb.
            const bool single_plane = (planes.size() < 3);
            EGLint encoding = single_plane ? EGL_ITU_REC601_EXT : encodingFromColorspace(colorspace);
            EGLint range    = single_plane ? EGL_YUV_NARROW_RANGE_EXT : rangeFromColorspace(colorspace);

            int out = m_thresholder.testFrame(
                yuv_data, encoding, range, type);

            if (out != 0) {
                /*
                From libcamera docs:

                The timestamp, expressed in nanoseconds, represents a
                monotonically increasing counter since the system boot time, as
                defined by the Linux-specific CLOCK_BOOTTIME clock id.
                */
                uint64_t sensorTimestamp = static_cast<uint64_t>(
                    request->metadata()
                        .get(libcamera::controls::SensorTimestamp)
                        .value_or(0));

                gpu_queue.push({out, type, sensorTimestamp});
            }

            std::chrono::duration<double, std::milli> elapsedMillis =
                steady_clock::now() - begintime;
            if (elapsedMillis > 0.9ms) {
                gpuTimeAvgMs =
                    approxRollingAverage(gpuTimeAvgMs, elapsedMillis.count());
                // std::cout << "GLProcess: " << elapsedMillis.count() <<
                // std::endl;
            }

            {
                std::lock_guard<std::mutex> lock{camera_stop_mutex};
                grabber.requeueRequest(request);
            }
        }
        m_thresholder.release();
    });

    display = std::thread([&]() {
        std::unordered_map<int, unsigned char *> mmaped;

        for (auto fd : fds) {
            auto mmap_ptr = mmap(nullptr, m_width * m_height * 4, PROT_READ,
                                 MAP_SHARED, fd, 0);
            if (mmap_ptr == MAP_FAILED) {
                throw std::runtime_error("failed to mmap pointer");
            }
            mmaped.emplace(fd, static_cast<unsigned char *>(mmap_ptr));
        }

        // double copyTimeAvgMs = 0;
        double fpsTimeAvgMs = 0;

        start_frame_grabber.count_down();
        auto lastTime = steady_clock::now();
        while (true) {
            // std::printf("Display thread!\n");
            auto data = gpu_queue.pop();
            if (data.fd == -1) {
                break;
            }

            auto mat_pair = MatPair(m_width, m_height);

            // Save the current shader idx
            mat_pair.frameProcessingType = static_cast<int32_t>(data.type);
            mat_pair.captureTimestamp = data.captureTimestamp;

            uint8_t *processed_out_buf = mat_pair.processed.data;
            uint8_t *color_out_buf = mat_pair.color.data;

            // auto begin_time = steady_clock::now();

            auto input_ptr = mmaped.at(data.fd);
            int bound = m_width * m_height;

            {
                struct dma_buf_sync dma_sync{};
                dma_sync.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW;
                int ret = ::ioctl(data.fd, DMA_BUF_IOCTL_SYNC, &dma_sync);
                if (ret)
                    throw std::runtime_error("failed to start DMA buf sync");
            }

            if (m_copyInput) {
                for (int i = 0; i < bound; i++) {
                    std::memcpy(color_out_buf + i * 3, input_ptr + i * 4, 3);
                }
            }

            if (m_copyOutput) {
                for (int i = 0; i < bound; i++) {
                    processed_out_buf[i] = input_ptr[i * 4 + 3];
                }
            }

            {
                struct dma_buf_sync dma_sync{};
                dma_sync.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
                int ret = ::ioctl(data.fd, DMA_BUF_IOCTL_SYNC, &dma_sync);
                if (ret)
                    throw std::runtime_error("failed to start DMA buf sync");
            }

            m_thresholder.returnBuffer(data.fd);
            outgoing.set(std::move(mat_pair));

            // std::chrono::duration<double, std::milli> elapsedMillis =
            //     steady_clock::now() - begin_time;
            // copyTimeAvgMs =
            //     approxRollingAverage(copyTimeAvgMs, elapsedMillis.count());
            // std::cout << "Copy: " << copyTimeAvgMs << std::endl;

            auto now = steady_clock::now();
            std::chrono::duration<double, std::milli> elapsed =
                (now - lastTime);
            fpsTimeAvgMs = approxRollingAverage(fpsTimeAvgMs, elapsed.count());
            // std::printf("Delta %.2f FPS: %.2f\n", fpsTimeAvgMs, 1000.0 /
            // fpsTimeAvgMs);
            lastTime = now;
        }

        for (const auto &[fd, pointer] : mmaped) {
            munmap(pointer, m_width * m_height * 4);
        }
    });

    start_frame_grabber.wait();

    {
        std::lock_guard<std::mutex> lock{camera_stop_mutex};
        return grabber.startAndQueue();
    }
}

void CameraRunner::stop() {
    std::printf("stopping all\n");
    // stop the camera
    {
        std::lock_guard<std::mutex> lock{camera_stop_mutex};
        grabber.stop();
    }

    // push sentinel value to stop threshold thread
    camera_queue.push(nullptr);
    threshold.join();

    // push sentinel value to stop display thread
    gpu_queue.push({-1, ProcessType::None, 0});
    display.join();

    std::printf("stopped all\n");
}
