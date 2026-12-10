package com.cosmothon.astropure

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.CheckBox
import android.widget.ImageView
import android.widget.ProgressBar
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.button.MaterialButton
import java.util.concurrent.Executors
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private val executor = Executors.newSingleThreadExecutor()
    @Volatile
    private var processor: AstroProcessor? = null
    @Volatile
    private var modelInitError: String? = null
    private var beforeBitmap: Bitmap? = null
    private var afterBitmap: Bitmap? = null
    private var showingAfter = true

    private lateinit var imgPreview: ImageView
    private lateinit var txtReport: TextView
    private lateinit var progressBar: ProgressBar
    private lateinit var btnProcess: MaterialButton
    private lateinit var btnToggle: MaterialButton
    private lateinit var btnSave: MaterialButton

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        try {
            val decoded = decodeSampledBitmap(uri, 1600)
            if (decoded == null) {
                Toast.makeText(this, "Could not decode selected image", Toast.LENGTH_SHORT).show()
                return@registerForActivityResult
            }
            beforeBitmap = decoded
            afterBitmap = null
            showingAfter = false
            imgPreview.setImageBitmap(beforeBitmap)
            btnProcess.isEnabled = true
            btnToggle.isEnabled = false
            btnSave.isEnabled = false
            txtReport.text = "Photo loaded (${decoded.width}x${decoded.height}). Tap Clean & Calibrate!"
        } catch (t: Throwable) {
            txtReport.text = "Failed to load photo: ${t.localizedMessage ?: t.javaClass.simpleName}"
        }
    }

    private fun decodeSampledBitmap(uri: Uri, maxDim: Int): Bitmap? {
        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, boundsOpts)
        }
        var inSampleSize = 1
        val maxSide = max(boundsOpts.outWidth, boundsOpts.outHeight)
        if (maxSide > maxDim) {
            while (maxSide / inSampleSize > maxDim * 2) {
                inSampleSize *= 2
            }
        }
        val decodeOpts = BitmapFactory.Options().apply {
            this.inSampleSize = inSampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return contentResolver.openInputStream(uri)?.use { stream ->
            BitmapFactory.decodeStream(stream, null, decodeOpts)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imgPreview = findViewById(R.id.imgPreview)
        txtReport = findViewById(R.id.txtReport)
        progressBar = findViewById(R.id.progressBar)
        btnProcess = findViewById(R.id.btnProcess)
        btnToggle = findViewById(R.id.btnToggleBeforeAfter)
        btnSave = findViewById(R.id.btnSave)

        val btnPick: MaterialButton = findViewById(R.id.btnPick)
        val chkBg: CheckBox = findViewById(R.id.chkBg)
        val chkTrails: CheckBox = findViewById(R.id.chkTrails)
        val seekStrength: SeekBar = findViewById(R.id.seekStrength)
        val txtStrength: TextView = findViewById(R.id.txtStrength)

        seekStrength.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar?, p: Int, fromUser: Boolean) {
                txtStrength.text = "AI Denoise Strength: $p%"
            }
            override fun onStartTrackingTouch(s: SeekBar?) {}
            override fun onStopTrackingTouch(s: SeekBar?) {}
        })

        txtReport.text = "Loading on-device AI models..."
        executor.execute {
            try {
                val p = AstroProcessor(applicationContext)
                processor = p
                runOnUiThread {
                    if (beforeBitmap == null) {
                        txtReport.text = "AI models ready! Pick a night-sky photo from your gallery to start."
                    }
                }
            } catch (t: Throwable) {
                modelInitError = t.localizedMessage ?: t.javaClass.simpleName
                runOnUiThread {
                    txtReport.text = "Model load error: $modelInitError"
                }
            }
        }

        btnPick.setOnClickListener {
            try {
                pickImage.launch("image/*")
            } catch (t: Throwable) {
                Toast.makeText(this, "Cannot open gallery: ${t.localizedMessage}", Toast.LENGTH_SHORT).show()
            }
        }

        btnProcess.setOnClickListener {
            val src = beforeBitmap ?: return@setOnClickListener
            val err = modelInitError
            if (err != null) {
                Toast.makeText(this, "AI init failed: $err", Toast.LENGTH_LONG).show()
                return@setOnClickListener
            }
            val proc = processor
            if (proc == null) {
                Toast.makeText(this, "AI models still loading, try again in 1s", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            progressBar.visibility = View.VISIBLE
            btnProcess.isEnabled = false
            val strength = seekStrength.progress / 100f
            val doBg = chkBg.isChecked
            val doTrails = chkTrails.isChecked

            executor.execute {
                try {
                    val res = proc.process(src, doBg, doTrails, strength)
                    runOnUiThread {
                        progressBar.visibility = View.GONE
                        btnProcess.isEnabled = true
                        afterBitmap = res.cleaned
                        showingAfter = true
                        imgPreview.setImageBitmap(afterBitmap)
                        btnToggle.isEnabled = true
                        btnToggle.text = "Show Before"
                        btnSave.isEnabled = true
                        txtReport.text = res.report
                    }
                } catch (t: Throwable) {
                    runOnUiThread {
                        progressBar.visibility = View.GONE
                        btnProcess.isEnabled = true
                        txtReport.text = "Processing error: ${t.localizedMessage ?: t.javaClass.simpleName}"
                    }
                }
            }
        }

        btnToggle.setOnClickListener {
            if (beforeBitmap == null || afterBitmap == null) return@setOnClickListener
            showingAfter = !showingAfter
            imgPreview.setImageBitmap(if (showingAfter) afterBitmap else beforeBitmap)
            btnToggle.text = if (showingAfter) "Show Before" else "Show After"
        }

        btnSave.setOnClickListener {
            val bmp = afterBitmap ?: return@setOnClickListener
            saveBitmapToGallery(bmp)
        }
    }

    private fun saveBitmapToGallery(bitmap: Bitmap) {
        try {
            val filename = "AstroPure_${System.currentTimeMillis()}.png"
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, filename)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/AstroPureAI")
                }
            }
            val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            if (uri != null) {
                contentResolver.openOutputStream(uri)?.use { out ->
                    bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                }
                Toast.makeText(this, "Saved to Pictures/AstroPureAI/$filename", Toast.LENGTH_LONG).show()
            } else {
                Toast.makeText(this, "Failed to create gallery entry", Toast.LENGTH_SHORT).show()
            }
        } catch (t: Throwable) {
            Toast.makeText(this, "Save failed: ${t.localizedMessage}", Toast.LENGTH_LONG).show()
        }
    }
}
