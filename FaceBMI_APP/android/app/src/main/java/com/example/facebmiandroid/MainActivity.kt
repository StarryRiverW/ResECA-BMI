package com.example.facebmiandroid

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.lifecycleScope
import com.example.facebmiandroid.ui.theme.FaceBMIAndroidTheme
import com.google.android.gms.tasks.Task
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.FloatBuffer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

private const val MODEL_NAME = "bmi_resnet101_eca.onnx"
private const val IMG_SIZE = 224
private const val MARGIN_RATIO = 0.15f
private val IMAGE_NET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val IMAGE_NET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

data class UiState(
    val sourceBitmap: Bitmap? = null,
    val faceBitmap: Bitmap? = null,
    val bmi: Float? = null,
    val category: String = "",
    val status: String = "请选择一张包含正脸的人像图片。",
    val detail: String = "",
    val isBusy: Boolean = false,
)

class MainActivity : ComponentActivity() {
    private val detector: FaceDetector by lazy {
        val options = FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_ACCURATE)
            .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_NONE)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.05f)
            .build()
        FaceDetection.getClient(options)
    }

    private var ortEnvironment: OrtEnvironment? = null
    private var ortSession: OrtSession? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            var uiState by remember { mutableStateOf(UiState()) }

            FaceBMIAndroidTheme {
                BmiApp(
                    uiState = uiState,
                    onCreateCameraUri = { createCameraImageUri() },
                    onPickImage = { uri ->
                        handleImage(uri) { newState -> uiState = newState }
                    },
                )
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        ortSession?.close()
        ortEnvironment?.close()
        detector.close()
    }

    private fun handleImage(uri: Uri, update: (UiState) -> Unit) {
        update(
            UiState(
                status = "正在读取图片...",
                isBusy = true,
            ),
        )

        lifecycleScope.launch {
            try {
                val sourceBitmap = withContext(Dispatchers.IO) {
                    loadBitmapFromUri(uri)
                }
                update(
                    UiState(
                        sourceBitmap = sourceBitmap,
                        status = "正在检测人脸...",
                        isBusy = true,
                    ),
                )

                val inferenceStarted = SystemClock.elapsedRealtime()
                val faces = detector.process(InputImage.fromBitmap(sourceBitmap, 0)).await()
                if (faces.isEmpty()) {
                    update(
                        UiState(
                            sourceBitmap = sourceBitmap,
                            status = "未检测到人脸，请换一张正脸清晰的图片。",
                        ),
                    )
                    return@launch
                }

                update(
                    UiState(
                        sourceBitmap = sourceBitmap,
                        status = "检测到 ${faces.size} 张人脸，正在预测 BMI...",
                        isBusy = true,
                    ),
                )

                val result = withContext(Dispatchers.Default) {
                    predictBmi(sourceBitmap, faces)
                }
                val elapsedMs = SystemClock.elapsedRealtime() - inferenceStarted
                update(
                    UiState(
                        sourceBitmap = sourceBitmap,
                        faceBitmap = result.faceBitmap,
                        bmi = result.bmi,
                        category = bmiCategory(result.bmi),
                        status = "分析完成。",
                        detail = "人脸数：${faces.size}；推理耗时：${elapsedMs} ms；输入张量：[1, 3, 224, 224]",
                    ),
                )
            } catch (error: Exception) {
                update(
                    UiState(
                        status = "处理失败：${error.message ?: "未知错误"}",
                    ),
                )
            }
        }
    }

    private fun createCameraImageUri(): Uri {
        val directory = File(cacheDir, "camera_images").also { it.mkdirs() }
        val timestamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val imageFile = File(directory, "face_bmi_$timestamp.jpg")
        return FileProvider.getUriForFile(
            this,
            "${packageName}.fileprovider",
            imageFile,
        )
    }

    private fun loadBitmapFromUri(uri: Uri): Bitmap {
        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: error("无法读取图片。")
        val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            ?: error("图片格式无法解析。")
        val orientation = try {
            ExifInterface(ByteArrayInputStream(bytes)).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        return applyExifOrientation(decoded, orientation)
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        var changed = true
        when (orientation) {
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            else -> changed = false
        }
        val oriented = if (changed) {
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        } else {
            bitmap
        }
        return oriented.copy(Bitmap.Config.ARGB_8888, false)
    }

    private fun predictBmi(sourceBitmap: Bitmap, faces: List<Face>): PredictionResult {
        val face = faces.maxByOrNull {
            it.boundingBox.width().coerceAtLeast(0) * it.boundingBox.height().coerceAtLeast(0)
        } ?: error("未检测到人脸。")
        val faceBitmap = cropFaceSquare(sourceBitmap, face.boundingBox)
        val input = bitmapToInputTensor(faceBitmap)
        val bmi = runOnnx(input)
        return PredictionResult(faceBitmap, bmi)
    }

    private fun cropFaceSquare(bitmap: Bitmap, box: Rect): Bitmap {
        val boxWidth = box.width().coerceAtLeast(1)
        val boxHeight = box.height().coerceAtLeast(1)
        val side = kotlin.math.ceil(maxOf(boxWidth, boxHeight) * (1f + MARGIN_RATIO * 2f)).toInt()
            .coerceAtLeast(1)
        val centerX = (box.left + box.right) / 2f
        val centerY = (box.top + box.bottom) / 2f
        val desiredLeft = kotlin.math.round(centerX - side / 2f).toInt()
        val desiredTop = kotlin.math.round(centerY - side / 2f).toInt()
        val desiredRight = desiredLeft + side
        val desiredBottom = desiredTop + side

        val srcLeft = desiredLeft.coerceIn(0, bitmap.width)
        val srcTop = desiredTop.coerceIn(0, bitmap.height)
        val srcRight = desiredRight.coerceIn(0, bitmap.width)
        val srcBottom = desiredBottom.coerceIn(0, bitmap.height)

        val square = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(square)
        canvas.drawColor(Color.rgb(124, 116, 104))

        if (srcRight > srcLeft && srcBottom > srcTop) {
            val dstLeft = srcLeft - desiredLeft
            val dstTop = srcTop - desiredTop
            val dst = Rect(
                dstLeft,
                dstTop,
                dstLeft + (srcRight - srcLeft),
                dstTop + (srcBottom - srcTop),
            )
            canvas.drawBitmap(bitmap, Rect(srcLeft, srcTop, srcRight, srcBottom), dst, null)
        }

        return Bitmap.createScaledBitmap(square, IMG_SIZE, IMG_SIZE, true)
    }

    private fun bitmapToInputTensor(bitmap: Bitmap): FloatArray {
        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        bitmap.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        val input = FloatArray(3 * IMG_SIZE * IMG_SIZE)

        for (index in pixels.indices) {
            val pixel = pixels[index]
            val r = Color.red(pixel) / 255f
            val g = Color.green(pixel) / 255f
            val b = Color.blue(pixel) / 255f
            input[index] = (r - IMAGE_NET_MEAN[0]) / IMAGE_NET_STD[0]
            input[IMG_SIZE * IMG_SIZE + index] = (g - IMAGE_NET_MEAN[1]) / IMAGE_NET_STD[1]
            input[2 * IMG_SIZE * IMG_SIZE + index] = (b - IMAGE_NET_MEAN[2]) / IMAGE_NET_STD[2]
        }
        return input
    }

    private fun runOnnx(input: FloatArray): Float {
        val env = getOrtEnvironment()
        val session = getOrtSession(env)
        val inputName = session.inputNames.first()
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), longArrayOf(1, 3, IMG_SIZE.toLong(), IMG_SIZE.toLong())).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { outputs ->
                val value = outputs[0].value
                return when (value) {
                    is Array<*> -> (value[0] as FloatArray)[0]
                    is FloatArray -> value[0]
                    else -> error("模型输出格式不正确。")
                }
            }
        }
    }

    private fun getOrtEnvironment(): OrtEnvironment {
        return ortEnvironment ?: OrtEnvironment.getEnvironment().also {
            ortEnvironment = it
        }
    }

    private fun getOrtSession(env: OrtEnvironment): OrtSession {
        return ortSession ?: env.createSession(copyModelToCache(), OrtSession.SessionOptions()).also {
            ortSession = it
        }
    }

    private fun copyModelToCache(): String {
        val modelFile = File(cacheDir, MODEL_NAME)
        if (!modelFile.exists() || modelFile.length() == 0L) {
            assets.open(MODEL_NAME).use { input ->
                FileOutputStream(modelFile).use { output ->
                    input.copyTo(output)
                }
            }
        }
        return modelFile.absolutePath
    }
}

data class PredictionResult(
    val faceBitmap: Bitmap,
    val bmi: Float,
)

private suspend fun <T> Task<T>.await(): T = suspendCancellableCoroutine { continuation ->
    addOnSuccessListener { result ->
        continuation.resume(result)
    }
    addOnFailureListener { error ->
        continuation.resumeWithException(error)
    }
}

private fun bmiCategory(value: Float): String {
    return when {
        value < 18.5f -> "偏瘦"
        value < 24.0f -> "正常"
        value < 28.0f -> "超重"
        else -> "肥胖"
    }
}

@Composable
fun BmiApp(
    uiState: UiState,
    onCreateCameraUri: () -> Uri,
    onPickImage: (Uri) -> Unit,
) {
    var cameraUri by remember { mutableStateOf<Uri?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            onPickImage(uri)
        }
    }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { success ->
        val capturedUri = cameraUri
        if (success && capturedUri != null) {
            onPickImage(capturedUri)
        }
    }

    Scaffold(modifier = Modifier.fillMaxSize()) { innerPadding ->
        Column(
            modifier = Modifier
                .padding(innerPadding)
                .padding(20.dp)
                .fillMaxSize()
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Text(
                text = "Face BMI",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = "选择一张人像图片，App 会检测人脸并预测 BMI。",
                style = MaterialTheme.typography.bodyMedium,
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Button(
                    onClick = { picker.launch("image/*") },
                    enabled = !uiState.isBusy,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("选择图片")
                }
                Button(
                    onClick = {
                        val uri = onCreateCameraUri()
                        cameraUri = uri
                        camera.launch(uri)
                    },
                    enabled = !uiState.isBusy,
                    modifier = Modifier.weight(1f),
                ) {
                    Text("拍照识别")
                }
            }

            StatusCard(uiState)

            uiState.sourceBitmap?.let {
                ImageCard(title = "原始图片", bitmap = it)
            }
            uiState.faceBitmap?.let {
                ImageCard(title = "模型输入人脸 224 x 224", bitmap = it)
            }
        }
    }
}

@Composable
private fun StatusCard(uiState: UiState) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (uiState.isBusy) {
                    CircularProgressIndicator(modifier = Modifier.width(24.dp).height(24.dp))
                    Spacer(modifier = Modifier.width(12.dp))
                }
                Text(uiState.status)
            }

            uiState.bmi?.let {
                Text(
                    text = "BMI：%.2f".format(it),
                    style = MaterialTheme.typography.headlineSmall,
                    fontWeight = FontWeight.Bold,
                )
                Text("分类：${uiState.category}")
            }
            if (uiState.detail.isNotBlank()) {
                Text(
                    text = uiState.detail,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
}

@Composable
private fun ImageCard(title: String, bitmap: Bitmap) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(title, fontWeight = FontWeight.SemiBold)
            Image(
                bitmap = bitmap.asImageBitmap(),
                contentDescription = title,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(260.dp),
                contentScale = ContentScale.Fit,
            )
        }
    }
}
