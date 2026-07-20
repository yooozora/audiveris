//------------------------------------------------------------------------------------------------//
//                                                                                                //
//                         M o r p h o   P r o c e s s o r   T e s t                             //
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

import static org.audiveris.omr.image.MorphoConstants.CIRCLE;
import static org.audiveris.omr.image.MorphoConstants.OFFSET0;
import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.fail;

import ij.process.ByteProcessor;

import org.junit.Assume;
import org.junit.Test;

import java.util.Arrays;
import java.util.Random;
import java.util.concurrent.atomic.AtomicInteger;

/** Class <code>MorphoProcessorTest</code> checks CPU fallback and OpenCL parity. */
public class MorphoProcessorTest
{
    private static final StructureElement STRUCTURE = new StructureElement(
            CIRCLE,
            1,
            2.5f,
            OFFSET0);

    @Test
    public void testCpuBackendDoesNotResolveAccelerator ()
    {
        final byte[] source = randomPixels(17, 13, 0xC0FFEE);
        final ByteProcessor expected = processor(source, 17, 13);
        final ByteProcessor actual = processor(source, 17, 13);
        final AtomicInteger resolutions = new AtomicInteger();
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphoProcessor tested = new MorphoProcessor(
                STRUCTURE,
                () -> {
                    resolutions.incrementAndGet();
                    throw new AssertionError("CPU backend resolved the accelerator");
                });

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.CPU, 0);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
        assertEquals(0, resolutions.get());
    }

    @Test
    public void testOpenClFailureFallsBackToCpu ()
    {
        final byte[] source = randomPixels(23, 19, 0xBAD5EED);
        final ByteProcessor expected = processor(source, 23, 19);
        final ByteProcessor actual = processor(source, 23, 19);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphoProcessor tested = new MorphoProcessor(
                STRUCTURE,
                () -> {
                    throw new IllegalStateException("forced unavailable accelerator");
                });

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.OPENCL, 0);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
    }

    @Test
    public void testOpenClFailureAfterMutationFallsBackFromOriginalPixels ()
    {
        final byte[] source = randomPixels(23, 19, 0xFA11BAC);
        final ByteProcessor expected = processor(source, 23, 19);
        final ByteProcessor actual = processor(source, 23, 19);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphologyAccelerator mutatingFailure = new MorphologyAccelerator()
        {
            @Override
            public Timings close (byte[] pixels,
                                  int width,
                                  int height,
                                  int[][] structure)
            {
                Arrays.fill(pixels, (byte) 0);
                throw new IllegalStateException("forced failure after partial output");
            }

            @Override
            public String deviceName ()
            {
                return "failing test device";
            }
        };
        final MorphoProcessor tested = new MorphoProcessor(STRUCTURE, () -> mutatingFailure);

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.OPENCL, 0);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
    }

    @Test
    public void testOpenClMetadataFailureFallsBackFromOriginalPixels ()
    {
        final byte[] source = randomPixels(23, 19, 0xDE71CE);
        final ByteProcessor expected = processor(source, 23, 19);
        final ByteProcessor actual = processor(source, 23, 19);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphologyAccelerator metadataFailure = new MorphologyAccelerator()
        {
            @Override
            public Timings close (byte[] pixels,
                                  int width,
                                  int height,
                                  int[][] structure)
            {
                Arrays.fill(pixels, (byte) 0);
                return new Timings(0, 0, 0, 0);
            }

            @Override
            public String deviceName ()
            {
                throw new IllegalStateException("forced metadata failure after output");
            }
        };
        final MorphoProcessor tested = new MorphoProcessor(STRUCTURE, () -> metadataFailure);

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.OPENCL, 0);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
    }

    @Test
    public void testOpenClLinkageErrorFallsBackToCpu ()
    {
        final byte[] source = randomPixels(19, 17, 0x11A6E);
        final ByteProcessor expected = processor(source, 19, 17);
        final ByteProcessor actual = processor(source, 19, 17);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphoProcessor tested = new MorphoProcessor(
                STRUCTURE,
                () -> {
                    throw new UnsatisfiedLinkError("forced missing native binding");
                });

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.OPENCL, 0);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
    }

    @Test
    public void testBelowEligibilityThresholdStaysOnCpu ()
    {
        final byte[] source = randomPixels(17, 13, 0x7A2E5A01);
        final ByteProcessor expected = processor(source, 17, 13);
        final ByteProcessor actual = processor(source, 17, 13);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final MorphoProcessor tested = new MorphoProcessor(
                STRUCTURE,
                () -> {
                    throw new AssertionError("Ineligible image resolved the accelerator");
                });

        reference.closeCpu(expected);
        tested.close(actual, MorphoProcessor.Backend.OPENCL, source.length + 1);

        assertArrayEquals((byte[]) expected.getPixels(), (byte[]) actual.getPixels());
    }

    @Test
    public void testAutoPublishesEligibleAcceleratorResult ()
    {
        final byte[] source = randomPixels(17, 13, 0xA070);
        final ByteProcessor actual = processor(source, 17, 13);
        final byte[] expected = new byte[source.length];
        Arrays.fill(expected, (byte) 42);
        final AtomicInteger calls = new AtomicInteger();
        final MorphologyAccelerator accelerator = new MorphologyAccelerator()
        {
            @Override
            public Timings close (byte[] pixels,
                                  int width,
                                  int height,
                                  int[][] structure)
            {
                calls.incrementAndGet();
                Arrays.fill(pixels, (byte) 42);
                return new Timings(1, 2, 3, 4);
            }

            @Override
            public String deviceName ()
            {
                return "test device";
            }
        };
        final MorphoProcessor tested = new MorphoProcessor(STRUCTURE, () -> accelerator);

        tested.close(actual, MorphoProcessor.Backend.AUTO, 0);

        assertArrayEquals(expected, (byte[]) actual.getPixels());
        assertEquals(1, calls.get());
    }

    @Test
    public void testBackendParsing ()
    {
        assertEquals(MorphoProcessor.Backend.CPU, MorphoProcessor.parseBackend("cpu"));
        assertEquals(MorphoProcessor.Backend.OPENCL, MorphoProcessor.parseBackend(" OpenCL "));
        assertEquals(MorphoProcessor.Backend.AUTO, MorphoProcessor.parseBackend("invalid"));
        assertEquals(MorphoProcessor.Backend.AUTO, MorphoProcessor.parseBackend(null));
    }

    @Test
    public void testOpenClMatchesCpuForEdgesAndRandomPixels ()
    {
        final MorphologyAccelerator accelerator;

        try {
            accelerator = OpenClMorphologyAccelerator.getInstance();
        } catch (RuntimeException | LinkageError ex) {
            Assume.assumeNoException("No OpenCL GPU is available", ex);
            return;
        }

        assertOpenClParity(accelerator, edgePixels(31, 29), 31, 29);
        assertOpenClParity(accelerator, randomPixels(127, 91, 0x5C02DA), 127, 91);
    }

    private static void assertOpenClParity (MorphologyAccelerator accelerator,
                                            byte[] source,
                                            int width,
                                            int height)
    {
        final ByteProcessor expected = processor(source, width, height);
        final MorphoProcessor reference = new MorphoProcessor(STRUCTURE, () -> null);
        final byte[] actual = source.clone();

        reference.closeCpu(expected);
        accelerator.close(actual, width, height, STRUCTURE.getVect());

        assertArrayEquals((byte[]) expected.getPixels(), actual);
    }

    private static byte[] edgePixels (int width,
                                      int height)
    {
        final byte[] pixels = new byte[width * height];

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                final int value = ((x == 0) || (y == 0) || (x == width - 1) || (y == height - 1))
                        ? 255 : (((x + y) % 3 == 0) ? 0 : 127);
                pixels[x + (width * y)] = (byte) value;
            }
        }

        return pixels;
    }

    private static ByteProcessor processor (byte[] pixels,
                                            int width,
                                            int height)
    {
        if (pixels.length != width * height) {
            fail("Invalid test image dimensions");
        }

        return new ByteProcessor(width, height, pixels.clone(), null);
    }

    private static byte[] randomPixels (int width,
                                        int height,
                                        long seed)
    {
        final byte[] pixels = new byte[width * height];
        new Random(seed).nextBytes(pixels);

        return pixels;
    }
}
