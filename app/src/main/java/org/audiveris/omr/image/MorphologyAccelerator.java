//------------------------------------------------------------------------------------------------//
//                                                                                                //
//                         M o r p h o l o g y   A c c e l e r a t o r                            //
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

/**
 * Interface <code>MorphologyAccelerator</code> performs a gray-level closing operation outside the
 * reference CPU implementation.
 */
interface MorphologyAccelerator
{
    /**
     * Run dilation followed by erosion and replace {@code pixels} with the result.
     *
     * @param pixels    unsigned gray levels stored as bytes
     * @param width     image width
     * @param height    image height
     * @param structure sparse structure element rows ({@code dy}, {@code dx}, {@code value})
     * @return measured transfer and kernel timings
     */
    Timings close (byte[] pixels,
                   int width,
                   int height,
                   int[][] structure);

    /**
     * Report the selected accelerator device.
     *
     * @return device name
     */
    String deviceName ();

    /** Host-side timings for one accelerated closing operation. */
    record Timings(long uploadNanos,
                   long dilationNanos,
                   long erosionNanos,
                   long downloadNanos)
    {
        long totalNanos ()
        {
            return uploadNanos + dilationNanos + erosionNanos + downloadNanos;
        }
    }
}
