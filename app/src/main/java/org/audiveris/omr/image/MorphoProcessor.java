//------------------------------------------------------------------------------------------------//
//                                                                                                //
//                                    M o r p h o P r o c e s s o r                               //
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

import org.audiveris.omr.constant.Constant;
import org.audiveris.omr.constant.ConstantSet;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import ij.process.ByteProcessor;

import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;

/**
 * Class <code>MorphoProcessor</code>
 *
 * @author ?
 */
public class MorphoProcessor
        implements MorphoConstants
{
    //~ Static fields/initializers -----------------------------------------------------------------

    private static final Constants constants = new Constants();

    private static final Logger logger = LoggerFactory.getLogger(MorphoProcessor.class);

    private static final AtomicBoolean openClFailureLogged = new AtomicBoolean();

    private static final AtomicBoolean invalidBackendLogged = new AtomicBoolean();

    public static final int BINF = -256;

    private static final int ORIG = 0;

    private static final int PLUS = 1;

    private static final int MINUS = -1;

    //~ Instance fields ----------------------------------------------------------------------------

    private final StructureElement se; //, down_se, up_se;

    private final StructureElement minus_se; //, down_se, up_se;

    private final StructureElement plus_se; //, down_se, up_se;

    private final LocalHistogram bh;

    private final LocalHistogram p_h;

    private final LocalHistogram m_h;

    private final int[][] pg;

    private final int[][] pg_plus;

    private final int[][] pg_minus;

    private final Supplier<MorphologyAccelerator> acceleratorSupplier;

    int width;

    int height;

    //~ Constructors -------------------------------------------------------------------------------

    /**
     * Creates a new instance of MorphoProcessor.
     *
     * @param se the structuring element for processing
     */
    public MorphoProcessor (StructureElement se)
    {
        this(se, OpenClMorphologyAccelerator::getInstance);
    }

    /**
     * Creates a processor with an accelerator supplier, primarily for deterministic fallback tests.
     *
     * @param se                  the structuring element for processing
     * @param acceleratorSupplier lazy accelerator supplier
     */
    MorphoProcessor (StructureElement se,
                     Supplier<MorphologyAccelerator> acceleratorSupplier)
    {
        this.se = se;
        this.acceleratorSupplier = acceleratorSupplier;
        width = se.getWidth();
        height = se.getHeight();
        minus_se = new StructureElement(se.H(se.Delta(SGRAD), HMINUS), width);
        plus_se = new StructureElement(se.H(se.Delta(NGRAD), HMINUS), width);
        bh = new LocalHistogram();
        p_h = new LocalHistogram();
        m_h = new LocalHistogram();
        pg = se.getVect();
        pg_plus = plus_se.getVect();
        pg_minus = minus_se.getVect();
    }

    //~ Methods ------------------------------------------------------------------------------------

    //-------//
    // close //
    //-------//
    /**
     * Performs graylevel dilation followed by graylevel erosion
     * with arbitrary structural element
     *
     * @param ip the ImageProcessor
     */
    public void close (ByteProcessor ip)
    {
        close(
                ip,
                parseBackend(constants.backend.getValue()),
                constants.minOpenClPixels.getValue());
    }

    /**
     * Performs closing with an explicit backend request and size threshold.
     *
     * @param ip            the ImageProcessor
     * @param backend       requested backend
     * @param minOpenClSize minimum image size eligible for OpenCL processing
     */
    void close (ByteProcessor ip,
                Backend backend,
                int minOpenClSize)
    {
        final byte[] pixels = (byte[]) ip.getPixels();
        final boolean largeEnough = pixels.length >= Math.max(0, minOpenClSize);
        final boolean tryOpenCl = (backend != Backend.CPU) && largeEnough;
        RuntimeException openClRuntimeFailure = null;
        LinkageError openClLinkageFailure = null;

        if (tryOpenCl) {
            final long openClStart = System.nanoTime();
            OpenClOutcome outcome = null;

            try {
                final MorphologyAccelerator accelerator = acceleratorSupplier.get();
                final long initializationNanos = System.nanoTime() - openClStart;
                long hostCopyStart = System.nanoTime();
                final byte[] acceleratedPixels = pixels.clone();
                long hostCopyNanos = System.nanoTime() - hostCopyStart;
                final MorphologyAccelerator.Timings timings = accelerator.close(
                        acceleratedPixels,
                        ip.getWidth(),
                        ip.getHeight(),
                        pg);
                final String deviceName = accelerator.deviceName();

                // Publish the accelerated result only after the complete backend call succeeds.
                // This keeps the reference pixels pristine when a driver fails after a partial
                // write, so the CPU fallback always starts from the original image.
                hostCopyStart = System.nanoTime();
                System.arraycopy(acceleratedPixels, 0, pixels, 0, pixels.length);
                hostCopyNanos += System.nanoTime() - hostCopyStart;
                outcome = new OpenClOutcome(
                        deviceName,
                        initializationNanos,
                        timings,
                        hostCopyNanos,
                        System.nanoTime() - openClStart);
            } catch (RuntimeException ex) {
                openClRuntimeFailure = ex;
            } catch (LinkageError ex) {
                openClLinkageFailure = ex;
            }

            if (outcome != null) {
                logger.info(
                        "Morphology backend=OPENCL requested={} device=\"{}\" pixels={} "
                                + "initMs={} uploadMs={} dilationMs={} erosionMs={} "
                                + "downloadMs={} hostCopyMs={} totalMs={}",
                        backend,
                        outcome.deviceName(),
                        pixels.length,
                        toMillis(outcome.initializationNanos()),
                        toMillis(outcome.timings().uploadNanos()),
                        toMillis(outcome.timings().dilationNanos()),
                        toMillis(outcome.timings().erosionNanos()),
                        toMillis(outcome.timings().downloadNanos()),
                        toMillis(outcome.hostCopyNanos()),
                        toMillis(outcome.totalNanos()));

                return;
            }

            final Throwable failure = (openClRuntimeFailure != null) //
                    ? openClRuntimeFailure : openClLinkageFailure;

            if (openClFailureLogged.compareAndSet(false, true)) {
                logger.warn(
                        "Morphology requested={} could not use OpenCL; falling back to CPU: {}",
                        backend,
                        failure.toString());
            } else {
                logger.debug("OpenCL morphology unavailable; using CPU", failure);
            }
        }

        final long cpuStart = System.nanoTime();
        closeCpu(ip);
        final long cpuNanos = System.nanoTime() - cpuStart;

        if (largeEnough) {
            logger.info(
                    "Morphology backend=CPU requested={} pixels={} totalMs={}",
                    backend,
                    pixels.length,
                    toMillis(cpuNanos));
        }
    }

    //----------//
    // closeCpu //
    //----------//
    /**
     * Reference Java implementation of gray-level dilation followed by erosion.
     *
     * @param ip the ImageProcessor
     */
    void closeCpu (ByteProcessor ip)
    {
        int width = ip.getWidth();
        int height = ip.getHeight();
        int w = this.width; //se.getWidth();
        int h = this.height; //se.getHeight();
        int min = 0; //,k=0,x=0,y=0;
        int max = 255; //,k=0,x=0,y=0;

        //  IJ.log("pg: "+pg.length);
        int sz = pg.length; //se.getWidth()*se.getHeight();

        byte[] pixels = (byte[]) ip.getPixels();
        byte[] newpix = new byte[pixels.length];
        byte[] newpix2 = new byte[pixels.length];
        int[] wnd = new int[sz];

        for (int row = 1; row <= height; row++) {
            for (int col = 0; col < width; col++) {
                int index = ((row - 1) * width) + col; //dilation step

                if (index < pixels.length) {
                    wnd = getMinMax(index, width, height, pixels, pg, DILATE);
                    max = wnd[1] - 255;
                    newpix[index] = (byte) (max & 0xFF);
                }

                int index2 = (((row - h - 1) * width) + col) - w; //erosion step

                if ((index2 >= 0) && (index2 < pixels.length)) {
                    wnd = getMinMax(index2, width, height, newpix, pg, ERODE);
                    min = wnd[0] + 255;
                    newpix2[index2] = (byte) (min & 0xFF);
                }
            }
        }

        for (int row = height; row <= (height + h); row++) {
            for (int col = 0; col < (width + w); col++) {
                int index2 = (((row - h - 1) * width) + col) - w; //erosion step

                if ((index2 >= 0) && (index2 < pixels.length)) {
                    wnd = getMinMax(index2, width, height, newpix, pg, ERODE);
                    min = wnd[0] + 255;
                    newpix2[index2] = (byte) (min & 0xFF);
                }
            }
        }

        System.arraycopy(newpix2, 0, pixels, 0, pixels.length);
    }

    //--------//
    // dilate //
    //--------//
    /**
     * Performs gray level dilation
     *
     * @param ip the ImageProcessor
     */
    public void dilate (ByteProcessor ip)
    {
        int width = ip.getWidth();
        int height = ip.getHeight();
        int max = 32_768; //,k=0,x=0,y=0;

        //int[][]pg=se.getVect();
        //  IJ.log("pg: "+pg.length);
        int sz = pg.length; //se.getWidth()*se.getHeight();

        byte[] pixels = (byte[]) ip.getPixels();
        int[] wnd = new int[sz];

        byte[] newpix = new byte[pixels.length];

        //int i,j=0;
        for (int c = 0; c < pixels.length; c++) {
            //i=c/width;
            //j=c%width;
            wnd = getMinMax(c, width, height, pixels, pg, DILATE);

            max = wnd[1] - 255;
            newpix[c] = (byte) (max & 0xFF);
        }

        System.arraycopy(newpix, 0, pixels, 0, pixels.length);
    }

    //-------//
    // erode //
    //-------//
    /**
     * Performs gray level erosion
     *
     * @param ip the ImageProcessor
     */
    public void erode (ByteProcessor ip)
    {
        int width = ip.getWidth();
        int height = ip.getHeight();
        int min = -32_767; //,k=0,x=0,y=0;

        int sz = pg.length; //se.getWidth()*se.getHeight();
        // byte[] p=(byte[])ip.convertToByte(false).getValues();

        byte[] pixels = (byte[]) ip.getPixels();

        int[] wnd = new int[sz];

        byte[] newpix = new byte[pixels.length];

        //int i,j=0;
        for (int c = 0; c < pixels.length; c++) {
            // i=c/width;
            // j=c%width;
            wnd = getMinMax(c, width, height, pixels, pg, ERODE);
            min = wnd[0] + 255;
            newpix[c] = (byte) (min & 0xFF);
        }

        System.arraycopy(newpix, 0, pixels, 0, pixels.length);
    }

    /**
     * Performs fast graylevel dilation followed by fast graylevel erosion
     * with arbitrary structural element
     *
     * @param ip the ImageProcessor
     */
    public void fclose (ByteProcessor ip)
    {
        //fastDilate(ip,se);
        //fastErode(ip,se);
        int width = ip.getWidth();
        int height = ip.getHeight();
        int max = 32_767; //,k=0,x=0,y=0;

        //int pgzise=pg.length;
        byte[] pixels = (byte[]) ip.getPixels();
        byte[] newpix = new byte[pixels.length];

        //String s="", s2="";
        int row = 0;

        //String s="", s2="";
        int z = 0;
        int index = 0;

        // Dilation loop
        for (row = 1; row <= height; row++) {
            z = (row - 1) * width;
            //    IJ.log("odd index  "+ z);
            bh.init(z, width, height, pixels, pg, 0);
            //  bh.doMaximum();
            max = bh.getMaximum();
            newpix[z] = (byte) (max & 0xFF);

            for (int col = 1; col < width; col++) {
                index = z + col;

                //          s2+=" "+index+"\r\n";
                try {
                    p_h.init(index, width, height, pixels, pg_plus, 0);
                    m_h.init(index - 1, width, height, pixels, pg_minus, 0);
                    bh.sub(m_h);
                    bh.add(p_h);
                    bh.doMaximum();
                    max = bh.getMaximum();
                    newpix[index] = (byte) (max & 0xFF);
                } catch (ArrayIndexOutOfBoundsException aiob) {
                    logger.warn(" out index: " + index);
                }
            } //odd loop
        }

        int min = -32_767; //,k=0,x=0,y=0;

        byte[] newpix2 = new byte[pixels.length];

        // Erosion loop
        //boolean changed=false;
        for (row = 1; row <= height; row++) {
            z = (row - 1) * width;
            //                                //    IJ.log("odd index  "+ z);
            bh.init(z, width, height, newpix, pg, 1);

            // bh.Log();
            //bh.doMinimum();
            min = bh.getMinimum();
            newpix2[z] = (byte) (min & 0xFF);

            for (int col = 1; col < width; col++) {
                index = z + col;

                try {
                    p_h.init(index, width, height, newpix, pg_plus, 1);
                    m_h.init(index - 1, width, height, newpix, pg_minus, 1);
                    bh.sub(m_h);
                    bh.add(p_h);

                    bh.doMinimum();

                    min = bh.getMinimum();
                    newpix2[index] = (byte) (min & 0xFF);
                } catch (ArrayIndexOutOfBoundsException aiob) {
                    logger.warn(" out index: {} min {}", index, min);
                }
            } //odd loop
        }

        System.arraycopy(newpix2, 0, pixels, 0, pixels.length);
    }

    private int[] getMinMax (int index,
                             int width,
                             int height,
                             byte[] pixels,
                             int[][] pg,
                             int type)
    {
        //  int[][]pg=se.getVectTransform(mType);
        int pgzise = pg.length;

        int[] wnd = new int[2];
        int i;
        int j;
        int k = 0;
        int x;
        int y = 0;
        int min = 255;
        int max = 0;

        i = index / width;
        j = index % width;

        for (int g = 0; g < pgzise; g++) {
            y = i + pg[g][0];
            x = j + pg[g][1];

            try {
                if ((x >= width) || (y >= height) || (x < 0) || (y < 0)) {
                    if (type == DILATE) {
                        k = 0;
                    }

                    if (type == ERODE) {
                        k = 255;
                    }
                } else {
                    k = pixels[x + (width * y)] & 0xFF;
                }
            } catch (ArrayIndexOutOfBoundsException ex) {
                k = x + (width * y);
                logger.warn("AIOB x: {} y: {} index: {}", x, y, k);
            }

            if (type == DILATE) {
                k += pg[g][2];
            }

            if (type == ERODE) {
                k -= pg[g][2];
            }

            if (k < min) {
                min = k;
            }

            if (k > max) {
                max = k;
            }
        }

        wnd[0] = min & 0xFF;
        wnd[1] = max & 0xFF;

        return wnd;
    }

    //--------------//
    // parseBackend //
    //--------------//
    static Backend parseBackend (String value)
    {
        try {
            return Backend.valueOf(value.trim().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException | NullPointerException ex) {
            if (invalidBackendLogged.compareAndSet(false, true)) {
                logger.warn(
                        "Unknown morphology backend '{}'; using AUTO (expected AUTO, CPU or OPENCL)",
                        value);
            }

            return Backend.AUTO;
        }
    }

    //----------//
    // toMillis //
    //----------//
    private static double toMillis (long nanos)
    {
        return Math.rint((nanos / 1_000.0)) / 1_000.0;
    }

    //------//
    // open //
    //------//
    /**
     * Performs graylevel erosion followed by graylevel dilation
     * with arbitrary structural element se
     *
     * @param ip the ImageProcessor
     */
    public void open (ByteProcessor ip)
    {
        int width = ip.getWidth();
        int height = ip.getHeight();
        int min = -32_767; //,k=0,x=0,y=0;
        int max = 32_768;
        int w = this.width; //se.getWidth();
        int h = this.height; //se.getHeight();
        // int[][] pg=se.getVect();

        int sz = pg.length;

        byte[] pixels = (byte[]) ip.getPixels();
        byte[] newpix = new byte[pixels.length];
        byte[] newpix2 = new byte[pixels.length];
        int[] wnd = new int[sz];

        //  int i,j=0;
        for (int row = 1; row <= height; row++) {
            for (int col = 0; col < width; col++) {
                int index = ((row - 1) * width) + col; //erosion step

                if (index < pixels.length) {
                    wnd = getMinMax(index, width, height, pixels, pg, ERODE);
                    min = wnd[0] + 255;
                    newpix[index] = (byte) (min & 0xFF);
                }

                int index2 = (((row - h - 1) * width) + col) - w; //dilation step

                if ((index2 >= 0) && (index2 < pixels.length)) {
                    wnd = getMinMax(index2, width, height, newpix, pg, DILATE);
                    max = wnd[1] - 255;
                    newpix2[index2] = (byte) (max & 0xFF);
                }
            }
        }

        for (int row = height; row <= (height + h); row++) {
            for (int col = 0; col < (width + w); col++) {
                int index2 = (((row - h - 1) * width) + col) - w; //dilation step

                if ((index2 >= 0) && (index2 < pixels.length)) {
                    wnd = getMinMax(index2, width, height, newpix, pg, DILATE);
                    max = wnd[1] - 255;
                    newpix2[index2] = (byte) (max & 0xFF);
                }
            }
        }

        System.arraycopy(newpix2, 0, pixels, 0, pixels.length);
    }

    //~ Inner Classes ------------------------------------------------------------------------------

    /** Available closing implementations. */
    enum Backend
    {
        /** Select OpenCL for large images and otherwise use the CPU. */
        AUTO,

        /** Always use the reference Java implementation. */
        CPU,

        /** Request OpenCL for eligible images, with automatic CPU fallback. */
        OPENCL
    }

    /** Successful accelerated result metadata, logged only after pixels have been published. */
    private record OpenClOutcome(String deviceName,
                                 long initializationNanos,
                                 MorphologyAccelerator.Timings timings,
                                 long hostCopyNanos,
                                 long totalNanos)
    {
    }

    //-----------//
    // Constants //
    //-----------//
    private static class Constants
            extends ConstantSet
    {
        private final Constant.String backend = new Constant.String(
                "AUTO",
                "Morphology closing backend: AUTO, CPU or OPENCL");

        private final Constant.Integer minOpenClPixels = new Constant.Integer(
                "pixel",
                1_000_000,
                "Minimum image size eligible for OpenCL morphology");
    }
}
