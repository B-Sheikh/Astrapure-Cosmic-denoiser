package com.cosmothon.astropure

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

data class ProcessOutput(
    val cleaned: Bitmap,
    val report: String
)

class AstroProcessor(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val n2nSession: OrtSession
    private val trailSession: OrtSession

    init {
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
        }
        val n2nFile = copyAssetToFilesDir(context, "astro_n2n.onnx")
        val trailFile = copyAssetToFilesDir(context, "trail_seg.onnx")
        n2nSession = env.createSession(n2nFile.absolutePath, opts)
        trailSession = env.createSession(trailFile.absolutePath, opts)
    }

    private fun copyAssetToFilesDir(context: Context, assetName: String): java.io.File {
        val outFile = java.io.File(context.filesDir, assetName)
        if (!outFile.exists() || outFile.length() == 0L) {
            context.assets.open(assetName).use { input ->
                java.io.FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            }
        }
        return outFile
    }

    fun process(
        srcBitmap: Bitmap,
        removeBg: Boolean,
        removeTrails: Boolean,
        denoiseStrength: Float
    ): ProcessOutput {
        // Resize safely to max 1280px on long side so mobile inference finishes in a few seconds
        val maxDim = 1280
        val scale = min(1f, maxDim.toFloat() / max(srcBitmap.width, srcBitmap.height).toFloat())
        val w = max(64, (srcBitmap.width * scale).toInt())
        val h = max(64, (srcBitmap.height * scale).toInt())
        val bmp = if (scale < 1f) Bitmap.createScaledBitmap(srcBitmap, w, h, true) else srcBitmap

        val n = w * h
        val pixels = IntArray(n)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)

        val r = FloatArray(n)
        val g = FloatArray(n)
        val b = FloatArray(n)
        for (i in 0 until n) {
            val c = pixels[i]
            r[i] = srgbToLinear(((c shr 16) and 0xFF) / 255f)
            g[i] = srgbToLinear(((c shr 8) and 0xFF) / 255f)
            b[i] = srgbToLinear((c and 0xFF) / 255f)
        }

        val snrBefore = estimateSnr(r, g, b, w, h)

        // 1. Blind Radial Vignetting Correction
        val vigFixed = blindVignetting(r, g, b, w, h)

        // 2. Sky Background Glow Removal (coarse 12x12 quantile grid)
        var bgGrad = 0f
        if (removeBg) {
            bgGrad = removeSkyGlow(r, g, b, w, h)
        }

        // Convert back to sRGB domain matching AstroN2NNet / TrailSegNet training space
        for (i in 0 until n) {
            r[i] = linearToSrgb(r[i])
            g[i] = linearToSrgb(g[i])
            b[i] = linearToSrgb(b[i])
        }

        // 3. On-Device TrailSegNet Satellite Trail Detection & Repair
        var trailPixelsFixed = 0
        if (removeTrails) {
            trailPixelsFixed = detectAndRepairTrails(r, g, b, w, h)
        }

        // 4. On-Device Tiled AstroN2NNet Denoising with Star-Core Protection & Zero-Mean Guard
        if (denoiseStrength > 0.02f) {
            tiledDenoise(r, g, b, w, h, denoiseStrength)
        }

        val snrAfter = estimateSnr(r, g, b, w, h)

        val outPixels = IntArray(n)
        for (i in 0 until n) {
            val ri = (r[i].coerceIn(0f, 1f) * 255f).toInt()
            val gi = (g[i].coerceIn(0f, 1f) * 255f).toInt()
            val bi = (b[i].coerceIn(0f, 1f) * 255f).toInt()
            outPixels[i] = Color.rgb(ri, gi, bi)
        }
        val outBmp = Bitmap.createBitmap(outPixels, w, h, Bitmap.Config.ARGB_8888)

        val report = buildString {
            appendLine("AstroPure AI On-Device Report (${w}x${h})")
            appendLine("• Blind Vignetting Corrected: $vigFixed")
            appendLine("• Sky Glow Gradient Removed: ${"%.4f".format(bgGrad)}")
            appendLine("• Satellite Trail Pixels Repaired: $trailPixelsFixed")
            appendLine("• Sky SNR: ${"%.1f".format(snrBefore)} → ${"%.1f".format(snrAfter)}")
            append("• Hallucination Guard: Star cores protected & zero-mean residual enforced")
        }
        return ProcessOutput(outBmp, report)
    }

    private fun srgbToLinear(x: Float): Float {
        val c = x.coerceIn(0f, 1f)
        return if (c <= 0.04045f) c / 12.92f else ((c + 0.055f) / 1.055f).pow(2.4f)
    }

    private fun linearToSrgb(x: Float): Float {
        val c = x.coerceIn(0f, 1f)
        return if (c <= 0.0031308f) c * 12.92f else 1.055f * c.pow(1f / 2.4f) - 0.055f
    }

    private fun blindVignetting(r: FloatArray, g: FloatArray, b: FloatArray, w: Int, h: Int): Boolean {
        val ch = max(16, h / 8)
        val cw = max(16, w / 8)
        val centerVals = ArrayList<Float>()
        for (y in h / 2 - ch until h / 2 + ch step 4) {
            for (x in w / 2 - cw until w / 2 + cw step 4) {
                val idx = y * w + x
                centerVals.add(0.2126f * r[idx] + 0.7152f * g[idx] + 0.0722f * b[idx])
            }
        }
        val cornerVals = ArrayList<Float>()
        for (y in 0 until ch step 4) {
            for (x in 0 until cw step 4) {
                val i1 = y * w + x
                val i2 = y * w + (w - 1 - x)
                val i3 = (h - 1 - y) * w + x
                val i4 = (h - 1 - y) * w + (w - 1 - x)
                cornerVals.add(0.2126f * r[i1] + 0.7152f * g[i1] + 0.0722f * b[i1])
                cornerVals.add(0.2126f * r[i2] + 0.7152f * g[i2] + 0.0722f * b[i2])
                cornerVals.add(0.2126f * r[i3] + 0.7152f * g[i3] + 0.0722f * b[i3])
                cornerVals.add(0.2126f * r[i4] + 0.7152f * g[i4] + 0.0722f * b[i4])
            }
        }
        centerVals.sort()
        cornerVals.sort()
        val cMed = centerVals[centerVals.size / 2]
        val eMed = cornerVals[cornerVals.size / 2]
        if (cMed <= 1e-4f) return false
        val ratio = (eMed / cMed).coerceIn(0.35f, 1.0f)
        if (ratio >= 0.94f) return false

        val k = 1f - ratio
        val cx = w * 0.5f
        val cy = h * 0.5f
        for (y in 0 until h) {
            val yn = (y - cy) / cy
            for (x in 0 until w) {
                val xn = (x - cx) / cx
                val r2 = ((xn * xn + yn * yn) * 0.5f).coerceIn(0f, 1.2f)
                val flat = (1f - 0.8f * k * r2).coerceIn(0.45f, 1f)
                val idx = y * w + x
                r[idx] = (r[idx] / flat).coerceIn(0f, 1f)
                g[idx] = (g[idx] / flat).coerceIn(0f, 1f)
                b[idx] = (b[idx] / flat).coerceIn(0f, 1f)
            }
        }
        return true
    }

    private fun removeSkyGlow(r: FloatArray, g: FloatArray, b: FloatArray, w: Int, h: Int): Float {
        val grid = 12
        val gw = grid
        val gh = grid
        val bgR = FloatArray(gw * gh)
        val bgG = FloatArray(gw * gh)
        val bgB = FloatArray(gw * gh)

        for (gy in 0 until gh) {
            val y0 = gy * h / gh
            val y1 = (gy + 1) * h / gh
            for (gx in 0 until gw) {
                val x0 = gx * w / gw
                val x1 = (gx + 1) * w / gw
                val vr = ArrayList<Float>()
                val vg = ArrayList<Float>()
                val vb = ArrayList<Float>()
                for (y in y0 until y1 step 4) {
                    for (x in x0 until x1 step 4) {
                        val idx = y * w + x
                        vr.add(r[idx]); vg.add(g[idx]); vb.add(b[idx])
                    }
                }
                vr.sort(); vg.sort(); vb.sort()
                val q = (vr.size * 0.22f).toInt().coerceIn(0, max(0, vr.size - 1))
                bgR[gy * gw + gx] = if (vr.isNotEmpty()) vr[q] else 0f
                bgG[gy * gw + gx] = if (vg.isNotEmpty()) vg[q] else 0f
                bgB[gy * gw + gx] = if (vb.isNotEmpty()) vb[q] else 0f
            }
        }

        val pedestal = 0.015f
        var maxG = 0f
        var minG = 1f
        for (y in 0 until h) {
            val fy = (y.toFloat() / h) * (gh - 1)
            val y0 = fy.toInt().coerceIn(0, gh - 2)
            val wy = fy - y0
            for (x in 0 until w) {
                val fx = (x.toFloat() / w) * (gw - 1)
                val x0 = fx.toInt().coerceIn(0, gw - 2)
                val wx = fx - x0
                val i00 = y0 * gw + x0
                val i10 = i00 + 1
                val i01 = i00 + gw
                val i11 = i01 + 1
                val sr = (1 - wy) * ((1 - wx) * bgR[i00] + wx * bgR[i10]) + wy * ((1 - wx) * bgR[i01] + wx * bgR[i11])
                val sg = (1 - wy) * ((1 - wx) * bgG[i00] + wx * bgG[i10]) + wy * ((1 - wx) * bgG[i01] + wx * bgG[i11])
                val sb = (1 - wy) * ((1 - wx) * bgB[i00] + wx * bgB[i10]) + wy * ((1 - wx) * bgB[i01] + wx * bgB[i11])
                maxG = max(maxG, sg)
                minG = min(minG, sg)
                val idx = y * w + x
                r[idx] = (r[idx] - 0.9f * (sr - pedestal)).coerceIn(0f, 1f)
                g[idx] = (g[idx] - 0.9f * (sg - pedestal)).coerceIn(0f, 1f)
                b[idx] = (b[idx] - 0.9f * (sb - pedestal)).coerceIn(0f, 1f)
            }
        }
        return max(0f, maxG - minG)
    }

    private fun detectAndRepairTrails(r: FloatArray, g: FloatArray, b: FloatArray, w: Int, h: Int): Int {
        val sw = 256
        val sh = 256
        val inBuf = FloatArray(3 * sw * sh)
        val lumSample = FloatArray(sw * sh)
        for (sy in 0 until sh) {
            val y = (sy * h) / sh
            for (sx in 0 until sw) {
                val x = (sx * w) / sw
                val idx = y * w + x
                lumSample[sy * sw + sx] = 0.2126f * r[idx] + 0.7152f * g[idx] + 0.0722f * b[idx]
            }
        }
        val sorted = lumSample.sortedArray()
        val med = sorted[sorted.size / 2]
        val devs = FloatArray(sorted.size) { abs(sorted[it] - med) }
        devs.sort()
        val scale = max(12f * 1.4826f * devs[devs.size / 2], 1e-4f)

        for (sy in 0 until sh) {
            val y = (sy * h) / sh
            for (sx in 0 until sw) {
                val x = (sx * w) / sw
                val idx = y * w + x
                val o = sy * sw + sx
                inBuf[o] = ((r[idx] - med) / scale + 0.15f).coerceIn(0f, 1f)
                inBuf[sw * sh + o] = ((g[idx] - med) / scale + 0.15f).coerceIn(0f, 1f)
                inBuf[2 * sw * sh + o] = ((b[idx] - med) / scale + 0.15f).coerceIn(0f, 1f)
            }
        }

        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inBuf), longArrayOf(1, 3, sh.toLong(), sw.toLong()))
        val logits = trailSession.run(mapOf("input" to tensor)).use { res ->
            (res[0].value as Array<Array<Array<FloatArray>>>)[0][0]
        }
        tensor.close()

        val mask = BooleanArray(w * h)
        var count = 0
        for (y in 0 until h) {
            val sy = (y * sh) / h
            for (x in 0 until w) {
                val sx = (x * sw) / w
                val prob = 1f / (1f + kotlin.math.exp(-logits[sy][sx]))
                if (prob > 0.65f) {
                    mask[y * w + x] = true
                    count++
                }
            }
        }
        if (count < 25) return 0

        val rOrig = r.copyOf()
        val gOrig = g.copyOf()
        val bOrig = b.copyOf()
        val rad = 6
        for (y in 0 until h) {
            for (x in 0 until w) {
                val idx = y * w + x
                if (!mask[idx]) continue
                var sr = 0f; var sg = 0f; var sb = 0f; var c = 0
                for (dy in -rad..rad step 2) {
                    val ny = (y + dy).coerceIn(0, h - 1)
                    for (dx in -rad..rad step 2) {
                        val nx = (x + dx).coerceIn(0, w - 1)
                        val nIdx = ny * w + nx
                        if (!mask[nIdx]) {
                            sr += rOrig[nIdx]; sg += gOrig[nIdx]; sb += bOrig[nIdx]; c++
                        }
                    }
                }
                if (c > 0) {
                    r[idx] = sr / c; g[idx] = sg / c; b[idx] = sb / c
                }
            }
        }
        return count
    }

    private fun tiledDenoise(r: FloatArray, g: FloatArray, b: FloatArray, w: Int, h: Int, strength: Float) {
        val tile = 256
        val overlap = 32
        val stride = tile - overlap
        val n = w * h

        val accR = FloatArray(n)
        val accG = FloatArray(n)
        val accB = FloatArray(n)
        val wAcc = FloatArray(n)

        val win = FloatArray(tile * tile)
        for (ty in 0 until tile) {
            val wy = sin(Math.PI * (ty + 1) / (tile + 1)).toFloat()
            for (tx in 0 until tile) {
                val wx = sin(Math.PI * (tx + 1) / (tile + 1)).toFloat()
                win[ty * tile + tx] = max(wy * wy * wx * wx, 1e-3f)
            }
        }

        val ys = ArrayList<Int>()
        var y = 0
        while (y < max(1, h - tile + 1)) { ys.add(y); y += stride }
        if (ys.last() + tile < h) ys.add(max(0, h - tile))

        val xs = ArrayList<Int>()
        var x = 0
        while (x < max(1, w - tile + 1)) { xs.add(x); x += stride }
        if (xs.last() + tile < w) xs.add(max(0, w - tile))

        val patch = FloatArray(3 * tile * tile)
        for (y0 in ys) {
            for (x0 in xs) {
                for (ty in 0 until tile) {
                    val sy = (y0 + ty).coerceIn(0, h - 1)
                    for (tx in 0 until tile) {
                        val sx = (x0 + tx).coerceIn(0, w - 1)
                        val sIdx = sy * w + sx
                        val pIdx = ty * tile + tx
                        patch[pIdx] = r[sIdx]
                        patch[tile * tile + pIdx] = g[sIdx]
                        patch[2 * tile * tile + pIdx] = b[sIdx]
                    }
                }
                val ten = OnnxTensor.createTensor(env, FloatBuffer.wrap(patch), longArrayOf(1, 3, tile.toLong(), tile.toLong()))
                val out = n2nSession.run(mapOf("input" to ten)).use { res ->
                    (res[0].value as Array<Array<Array<FloatArray>>>)[0]
                }
                ten.close()

                for (ty in 0 until tile) {
                    val sy = y0 + ty
                    if (sy >= h) continue
                    for (tx in 0 until tile) {
                        val sx = x0 + tx
                        if (sx >= w) continue
                        val dIdx = sy * w + sx
                        val wt = win[ty * tile + tx]
                        accR[dIdx] += out[0][ty][tx] * wt
                        accG[dIdx] += out[1][ty][tx] * wt
                        accB[dIdx] += out[2][ty][tx] * wt
                        wAcc[dIdx] += wt
                    }
                }
            }
        }

        // Zero-mean residual enforcement + star-core PSF protection + peak guard
        var meanShiftR = 0.0; var meanShiftG = 0.0; var meanShiftB = 0.0
        for (i in 0 until n) {
            val wt = max(wAcc[i], 1e-6f)
            val dr = accR[i] / wt
            val dg = accG[i] / wt
            val db = accB[i] / wt
            meanShiftR += (dr - r[i])
            meanShiftG += (dg - g[i])
            meanShiftB += (db - b[i])
        }
        val msR = (meanShiftR / n).toFloat()
        val msG = (meanShiftG / n).toFloat()
        val msB = (meanShiftB / n).toFloat()

        // Compute sky MAD for star protection
        val lumSample = FloatArray(min(n, 4096)) { i ->
            val idx = (i.toLong() * n / min(n, 4096)).toInt()
            0.2126f * r[idx] + 0.7152f * g[idx] + 0.0722f * b[idx]
        }
        lumSample.sort()
        val med = lumSample[lumSample.size / 2]
        val devs = FloatArray(lumSample.size) { abs(lumSample[it] - med) }
        devs.sort()
        val starThresh = med + 8f * 1.4826f * max(devs[devs.size / 2], 1e-4f)

        for (i in 0 until n) {
            val wt = max(wAcc[i], 1e-6f)
            val dr = (accR[i] / wt - msR).coerceIn(0f, 1f)
            val dg = (accG[i] / wt - msG).coerceIn(0f, 1f)
            val db = (accB[i] / wt - msB).coerceIn(0f, 1f)

            val lum = 0.2126f * r[i] + 0.7152f * g[i] + 0.0722f * b[i]
            val starMask = ((lum - starThresh) / max(starThresh * 0.5f, 1e-3f)).coerceIn(0f, 1f)
            val eff = strength * (1f - 0.92f * starMask)

            var outR = r[i] * (1f - eff) + dr * eff
            var outG = g[i] * (1f - eff) + dg * eff
            var outB = b[i] * (1f - eff) + db * eff

            if (starMask < 0.05f) {
                if (outR > r[i]) outR = 0.3f * outR + 0.7f * r[i]
                if (outG > g[i]) outG = 0.3f * outG + 0.7f * g[i]
                if (outB > b[i]) outB = 0.3f * outB + 0.7f * b[i]
            }
            r[i] = outR.coerceIn(0f, 1f)
            g[i] = outG.coerceIn(0f, 1f)
            b[i] = outB.coerceIn(0f, 1f)
        }
    }

    private fun estimateSnr(r: FloatArray, g: FloatArray, b: FloatArray, w: Int, h: Int): Float {
        val n = w * h
        val sample = FloatArray(min(n, 8192)) { i ->
            val idx = (i.toLong() * n / min(n, 8192)).toInt()
            0.2126f * r[idx] + 0.7152f * g[idx] + 0.0722f * b[idx]
        }
        sample.sort()
        val med = sample[sample.size / 2]
        val p99 = sample[(sample.size * 0.99f).toInt().coerceIn(0, sample.size - 1)]
        val devs = FloatArray(sample.size) { abs(sample[it] - med) }
        devs.sort()
        val sigma = max(1.4826f * devs[devs.size / 2], 1e-5f)
        return max(0f, (p99 - med) / sigma)
    }
}
