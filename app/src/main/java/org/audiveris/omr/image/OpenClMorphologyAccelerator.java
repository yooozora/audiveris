//------------------------------------------------------------------------------------------------//
//                                                                                                //
//                   O p e n C l   M o r p h o l o g y   A c c e l e r a t o r                  //
//                                                                                                //
//------------------------------------------------------------------------------------------------//
// <editor-fold defaultstate="collapsed" desc="hdr">
//
//  Copyright © Audiveris 2026. All rights reserved.
//
//  This program is free software: you can redistribute it and/or modify it under the terms of the
//  GNU Affero General Public License as published by the Free Software Foundation, either version
//  3 of the License, or (at your option) any later version.
//
//  This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
//  without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
//  See the GNU Affero General Public License for more details.
//
//  You should have received a copy of the GNU Affero General Public License along with this
//  program.  If not, see <http://www.gnu.org/licenses/>.
//------------------------------------------------------------------------------------------------//
// </editor-fold>
package org.audiveris.omr.image;

import static org.jocl.CL.CL_CONTEXT_PLATFORM;
import static org.jocl.CL.CL_DEVICE_NAME;
import static org.jocl.CL.CL_DEVICE_TYPE_GPU;
import static org.jocl.CL.CL_MEM_READ_ONLY;
import static org.jocl.CL.CL_MEM_READ_WRITE;
import static org.jocl.CL.CL_MEM_WRITE_ONLY;
import static org.jocl.CL.CL_TRUE;
import static org.jocl.CL.clBuildProgram;
import static org.jocl.CL.clCreateBuffer;
import static org.jocl.CL.clCreateCommandQueue;
import static org.jocl.CL.clCreateContext;
import static org.jocl.CL.clCreateKernel;
import static org.jocl.CL.clCreateProgramWithSource;
import static org.jocl.CL.clEnqueueNDRangeKernel;
import static org.jocl.CL.clEnqueueReadBuffer;
import static org.jocl.CL.clEnqueueWriteBuffer;
import static org.jocl.CL.clFinish;
import static org.jocl.CL.clGetDeviceIDs;
import static org.jocl.CL.clGetDeviceInfo;
import static org.jocl.CL.clGetPlatformIDs;
import static org.jocl.CL.clReleaseCommandQueue;
import static org.jocl.CL.clReleaseContext;
import static org.jocl.CL.clReleaseKernel;
import static org.jocl.CL.clReleaseMemObject;
import static org.jocl.CL.clReleaseProgram;
import static org.jocl.CL.clSetKernelArg;

import org.jocl.CL;
import org.jocl.CLException;
import org.jocl.Pointer;
import org.jocl.Sizeof;
import org.jocl.cl_command_queue;
import org.jocl.cl_context;
import org.jocl.cl_context_properties;
import org.jocl.cl_device_id;
import org.jocl.cl_kernel;
import org.jocl.cl_mem;
import org.jocl.cl_platform_id;
import org.jocl.cl_program;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.nio.charset.StandardCharsets;

/**
 * Class <code>OpenClMorphologyAccelerator</code> runs Audiveris gray-level closing on the first
 * available OpenCL GPU.
 * <p>
 * The context, program and kernels are reused for the process lifetime. Per-image device buffers
 * are always released after use. Integer-only kernels intentionally mirror the reference Java
 * byte wrapping and out-of-bounds rules.
 */
final class OpenClMorphologyAccelerator
        implements MorphologyAccelerator
{
    //~ Static fields/initializers -----------------------------------------------------------------

    private static final Logger logger = LoggerFactory.getLogger(OpenClMorphologyAccelerator.class);

    private static final String PROGRAM_SOURCE = """
            __kernel void dilate(
                    __global const uchar *source,
                    __global uchar *target,
                    const int width,
                    const int height,
                    __global const int *structure,
                    const int structureSize,
                    const int pixelCount)
            {
                const int index = (int) get_global_id(0);
                if (index >= pixelCount) return;

                const int row = index / width;
                const int col = index - row * width;
                int maximum = 0;

                for (int i = 0; i < structureSize; i++) {
                    const int base = 3 * i;
                    const int y = row + structure[base];
                    const int x = col + structure[base + 1];
                    int value = 0;

                    if (x >= 0 && x < width && y >= 0 && y < height) {
                        value = (int) source[x + width * y];
                    }

                    value += structure[base + 2];
                    maximum = max(maximum, value);
                }

                target[index] = (uchar) (((maximum & 255) - 255) & 255);
            }

            __kernel void erode(
                    __global const uchar *source,
                    __global uchar *target,
                    const int width,
                    const int height,
                    __global const int *structure,
                    const int structureSize,
                    const int pixelCount)
            {
                const int index = (int) get_global_id(0);
                if (index >= pixelCount) return;

                const int row = index / width;
                const int col = index - row * width;
                int minimum = 255;

                for (int i = 0; i < structureSize; i++) {
                    const int base = 3 * i;
                    const int y = row + structure[base];
                    const int x = col + structure[base + 1];
                    int value = 255;

                    if (x >= 0 && x < width && y >= 0 && y < height) {
                        value = (int) source[x + width * y];
                    }

                    value -= structure[base + 2];
                    minimum = min(minimum, value);
                }

                target[index] = (uchar) (((minimum & 255) + 255) & 255);
            }
            """;

    //~ Instance fields ----------------------------------------------------------------------------

    private final cl_context context;

    private final cl_command_queue queue;

    private final cl_program program;

    private final cl_kernel dilationKernel;

    private final cl_kernel erosionKernel;

    private final String deviceName;

    private boolean released;

    //~ Constructors -------------------------------------------------------------------------------

    private OpenClMorphologyAccelerator ()
    {
        CL.setExceptionsEnabled(true);

        final Resources resources = createResources();
        context = resources.context();
        queue = resources.queue();
        program = resources.program();
        dilationKernel = resources.dilationKernel();
        erosionKernel = resources.erosionKernel();
        deviceName = resources.deviceName();

        Runtime.getRuntime().addShutdownHook(
                new Thread(this::release, "audiveris-opencl-morphology-shutdown"));
    }

    //~ Methods ------------------------------------------------------------------------------------

    //-------//
    // close //
    //-------//
    @Override
    public synchronized Timings close (byte[] pixels,
                                       int width,
                                       int height,
                                       int[][] structure)
    {
        if (released) {
            throw new IllegalStateException("OpenCL morphology backend is already released");
        }
        if ((width <= 0) || (height <= 0) || (pixels.length != width * height)) {
            throw new IllegalArgumentException("Invalid image dimensions");
        }
        if (structure.length == 0) {
            throw new IllegalArgumentException("Empty morphology structure element");
        }

        final int[] flatStructure = flatten(structure);
        final long pixelBytes = (long) pixels.length * Sizeof.cl_uchar;
        final long structureBytes = (long) flatStructure.length * Sizeof.cl_int;
        cl_mem sourceMem = null;
        cl_mem intermediateMem = null;
        cl_mem targetMem = null;
        cl_mem structureMem = null;

        try {
            sourceMem = clCreateBuffer(context, CL_MEM_READ_ONLY, pixelBytes, null, null);
            intermediateMem = clCreateBuffer(context, CL_MEM_READ_WRITE, pixelBytes, null, null);
            targetMem = clCreateBuffer(context, CL_MEM_WRITE_ONLY, pixelBytes, null, null);
            structureMem = clCreateBuffer(context, CL_MEM_READ_ONLY, structureBytes, null, null);

            long start = System.nanoTime();
            clEnqueueWriteBuffer(
                    queue,
                    sourceMem,
                    CL_TRUE,
                    0,
                    pixelBytes,
                    Pointer.to(pixels),
                    0,
                    null,
                    null);
            clEnqueueWriteBuffer(
                    queue,
                    structureMem,
                    CL_TRUE,
                    0,
                    structureBytes,
                    Pointer.to(flatStructure),
                    0,
                    null,
                    null);
            final long uploadNanos = System.nanoTime() - start;

            setKernelArguments(
                    dilationKernel,
                    sourceMem,
                    intermediateMem,
                    width,
                    height,
                    structureMem,
                    structure.length,
                    pixels.length);
            start = System.nanoTime();
            clEnqueueNDRangeKernel(
                    queue,
                    dilationKernel,
                    1,
                    null,
                    new long[] { pixels.length },
                    null,
                    0,
                    null,
                    null);
            clFinish(queue);
            final long dilationNanos = System.nanoTime() - start;

            setKernelArguments(
                    erosionKernel,
                    intermediateMem,
                    targetMem,
                    width,
                    height,
                    structureMem,
                    structure.length,
                    pixels.length);
            start = System.nanoTime();
            clEnqueueNDRangeKernel(
                    queue,
                    erosionKernel,
                    1,
                    null,
                    new long[] { pixels.length },
                    null,
                    0,
                    null,
                    null);
            clFinish(queue);
            final long erosionNanos = System.nanoTime() - start;

            start = System.nanoTime();
            clEnqueueReadBuffer(
                    queue,
                    targetMem,
                    CL_TRUE,
                    0,
                    pixelBytes,
                    Pointer.to(pixels),
                    0,
                    null,
                    null);
            final long downloadNanos = System.nanoTime() - start;

            return new Timings(uploadNanos, dilationNanos, erosionNanos, downloadNanos);
        } finally {
            releaseMem(structureMem);
            releaseMem(targetMem);
            releaseMem(intermediateMem);
            releaseMem(sourceMem);
        }
    }

    //------------//
    // deviceName //
    //------------//
    @Override
    public String deviceName ()
    {
        return deviceName;
    }

    //----------//
    // findGpu //
    //----------//
    private static DeviceSelection findGpu ()
    {
        final int[] platformCount = new int[1];
        clGetPlatformIDs(0, null, platformCount);
        final cl_platform_id[] platforms = new cl_platform_id[platformCount[0]];
        clGetPlatformIDs(platforms.length, platforms, null);

        for (cl_platform_id platform : platforms) {
            try {
                final int[] deviceCount = new int[1];
                clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, null, deviceCount);

                if (deviceCount[0] > 0) {
                    final cl_device_id[] devices = new cl_device_id[deviceCount[0]];
                    clGetDeviceIDs(
                            platform,
                            CL_DEVICE_TYPE_GPU,
                            devices.length,
                            devices,
                            null);

                    return new DeviceSelection(platform, devices[0]);
                }
            } catch (CLException ignored) {
                // This platform simply has no usable GPU device. Try the next platform.
            }
        }

        throw new IllegalStateException("No OpenCL GPU device is available");
    }

    //-----------------//
    // createResources //
    //-----------------//
    @SuppressWarnings("deprecation")
    private static Resources createResources ()
    {
        cl_context context = null;
        cl_command_queue queue = null;
        cl_program program = null;
        cl_kernel dilationKernel = null;
        cl_kernel erosionKernel = null;

        try {
            final DeviceSelection selection = findGpu();
            final cl_context_properties properties = new cl_context_properties();
            properties.addProperty(CL_CONTEXT_PLATFORM, selection.platform());

            context = clCreateContext(
                    properties,
                    1,
                    new cl_device_id[] { selection.device() },
                    null,
                    null,
                    null);
            queue = clCreateCommandQueue(context, selection.device(), 0, null);
            program = clCreateProgramWithSource(
                    context,
                    1,
                    new String[] { PROGRAM_SOURCE },
                    null,
                    null);
            clBuildProgram(program, 0, null, null, null, null);
            dilationKernel = clCreateKernel(program, "dilate", null);
            erosionKernel = clCreateKernel(program, "erode", null);

            return new Resources(
                    context,
                    queue,
                    program,
                    dilationKernel,
                    erosionKernel,
                    readDeviceString(selection.device(), CL_DEVICE_NAME));
        } catch (RuntimeException | LinkageError ex) {
            releaseKernel(erosionKernel, "erosion kernel");
            releaseKernel(dilationKernel, "dilation kernel");
            releaseProgram(program);
            releaseQueue(queue);
            releaseContext(context);
            throw ex;
        }
    }

    //---------//
    // flatten //
    //---------//
    private static int[] flatten (int[][] structure)
    {
        final int[] flat = new int[structure.length * 3];

        for (int i = 0; i < structure.length; i++) {
            if (structure[i].length < 3) {
                throw new IllegalArgumentException("Invalid morphology structure element entry");
            }

            System.arraycopy(structure[i], 0, flat, i * 3, 3);
        }

        return flat;
    }

    //-------------//
    // getInstance //
    //-------------//
    static OpenClMorphologyAccelerator getInstance ()
    {
        return Holder.INSTANCE;
    }

    //------------//
    // readDeviceString //
    //------------//
    private static String readDeviceString (cl_device_id device,
                                            int parameter)
    {
        final long[] size = new long[1];
        clGetDeviceInfo(device, parameter, 0, null, size);
        final byte[] data = new byte[(int) size[0]];
        clGetDeviceInfo(device, parameter, data.length, Pointer.to(data), null);

        int length = data.length;
        while ((length > 0) && (data[length - 1] == 0)) {
            length--;
        }

        return new String(data, 0, length, StandardCharsets.UTF_8);
    }

    //---------//
    // release //
    //---------//
    private synchronized void release ()
    {
        if (!released) {
            released = true;
            releaseKernel(erosionKernel, "erosion kernel");
            releaseKernel(dilationKernel, "dilation kernel");
            releaseProgram(program);
            releaseQueue(queue);
            releaseContext(context);
        }
    }

    //------------//
    // releaseMem //
    //------------//
    private static void releaseMem (cl_mem memory)
    {
        if (memory != null) {
            try {
                clReleaseMemObject(memory);
            } catch (RuntimeException | LinkageError ex) {
                logger.warn("Could not release an OpenCL morphology buffer", ex);
            }
        }
    }

    //---------------//
    // releaseKernel //
    //---------------//
    private static void releaseKernel (cl_kernel kernel,
                                       String label)
    {
        if (kernel != null) {
            try {
                clReleaseKernel(kernel);
            } catch (RuntimeException | LinkageError ex) {
                logger.warn("Could not release OpenCL morphology {}", label, ex);
            }
        }
    }

    //----------------//
    // releaseProgram //
    //----------------//
    private static void releaseProgram (cl_program program)
    {
        if (program != null) {
            try {
                clReleaseProgram(program);
            } catch (RuntimeException | LinkageError ex) {
                logger.warn("Could not release the OpenCL morphology program", ex);
            }
        }
    }

    //--------------//
    // releaseQueue //
    //--------------//
    private static void releaseQueue (cl_command_queue queue)
    {
        if (queue != null) {
            try {
                clReleaseCommandQueue(queue);
            } catch (RuntimeException | LinkageError ex) {
                logger.warn("Could not release the OpenCL morphology command queue", ex);
            }
        }
    }

    //----------------//
    // releaseContext //
    //----------------//
    private static void releaseContext (cl_context context)
    {
        if (context != null) {
            try {
                clReleaseContext(context);
            } catch (RuntimeException | LinkageError ex) {
                logger.warn("Could not release the OpenCL morphology context", ex);
            }
        }
    }

    //---------------//
    // setKernelArguments //
    //---------------//
    private static void setKernelArguments (cl_kernel kernel,
                                            cl_mem source,
                                            cl_mem target,
                                            int width,
                                            int height,
                                            cl_mem structure,
                                            int structureSize,
                                            int pixelCount)
    {
        clSetKernelArg(kernel, 0, Sizeof.cl_mem, Pointer.to(source));
        clSetKernelArg(kernel, 1, Sizeof.cl_mem, Pointer.to(target));
        clSetKernelArg(kernel, 2, Sizeof.cl_int, Pointer.to(new int[] { width }));
        clSetKernelArg(kernel, 3, Sizeof.cl_int, Pointer.to(new int[] { height }));
        clSetKernelArg(kernel, 4, Sizeof.cl_mem, Pointer.to(structure));
        clSetKernelArg(kernel, 5, Sizeof.cl_int, Pointer.to(new int[] { structureSize }));
        clSetKernelArg(kernel, 6, Sizeof.cl_int, Pointer.to(new int[] { pixelCount }));
    }

    //~ Inner Classes ------------------------------------------------------------------------------

    private record DeviceSelection(cl_platform_id platform, cl_device_id device)
    {
    }

    private record Resources(cl_context context,
                             cl_command_queue queue,
                             cl_program program,
                             cl_kernel dilationKernel,
                             cl_kernel erosionKernel,
                             String deviceName)
    {
    }

    private static final class Holder
    {
        private static final OpenClMorphologyAccelerator INSTANCE =
                new OpenClMorphologyAccelerator();
    }
}
