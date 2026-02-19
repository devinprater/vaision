package com.example.vaision

import android.accessibilityservice.AccessibilityButtonController
import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityService.GestureResultCallback
import android.accessibilityservice.AccessibilityService.ScreenshotResult
import android.accessibilityservice.AccessibilityService.TakeScreenshotCallback
import android.accessibilityservice.AccessibilityServiceInfo
import android.accessibilityservice.GestureDescription
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.PointF
import android.graphics.Rect
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.util.Log
import android.util.TypedValue
import android.view.Display
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import com.google.gson.JsonArray
import com.google.gson.JsonParser
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.genai.llminference.GraphOptions
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import com.google.mediapipe.tasks.genai.llminference.LlmInferenceSession
import com.google.mlkit.genai.common.DownloadStatus
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.common.GenAiException
import com.google.mlkit.genai.prompt.GenerateContentRequest
import com.google.mlkit.genai.prompt.Generation
import com.google.mlkit.genai.prompt.ImagePart
import com.google.mlkit.genai.prompt.TextPart
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.flow.collect
import java.io.File
import java.util.Locale
import kotlin.coroutines.resume
import kotlin.math.max
import kotlin.math.roundToInt

class VisualBridgeAccessibilityService : AccessibilityService(), TextToSpeech.OnInitListener {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val tapChannel = Channel<PointF>(capacity = Channel.CONFLATED)
    private val overlayViews = mutableListOf<View>()
    private val generativeModel by lazy { Generation.getClient() }

    private var bridgeJob: Job? = null
    private var isRunning = false
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var accessibilityButtonCallback: AccessibilityButtonController.AccessibilityButtonCallback? = null
    private var lastFrameHash: Int? = null
    private var lastGenAiUnavailableReason: String? = null
    private var activeModelBackend: ModelBackend = ModelBackend.AICORE
    private var gemmaInference: LlmInference? = null
    private var activeGemmaModelPath: String? = null

    private lateinit var windowManager: WindowManager

    private val minTouchTargetPx: Int by lazy {
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            48f,
            resources.displayMetrics,
        ).roundToInt()
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
        tts = TextToSpeech(this, this)

        serviceInfo = serviceInfo.apply {
            flags = flags or
                AccessibilityServiceInfo.FLAG_REQUEST_ACCESSIBILITY_BUTTON or
                AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS or
                AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS
        }

        registerAccessibilityButtonCallback()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Event stream is not used; control flow is button-driven.
    }

    override fun onInterrupt() {
        speak("Visual bridge interrupted.")
    }

    override fun onDestroy() {
        stopBridge(announce = false)
        unregisterAccessibilityButtonCallback()
        generativeModel.close()
        gemmaInference?.close()
        gemmaInference = null
        tts?.shutdown()
        tts = null
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onInit(status: Int) {
        ttsReady = status == TextToSpeech.SUCCESS
        if (ttsReady) {
            tts?.language = Locale.US
        }
    }

    private fun registerAccessibilityButtonCallback() {
        val callback = object : AccessibilityButtonController.AccessibilityButtonCallback() {
            override fun onClicked(controller: AccessibilityButtonController) {
                toggleBridge()
            }
        }
        accessibilityButtonController.registerAccessibilityButtonCallback(callback, Handler(Looper.getMainLooper()))
        accessibilityButtonCallback = callback
    }

    private fun unregisterAccessibilityButtonCallback() {
        val callback = accessibilityButtonCallback ?: return
        accessibilityButtonController.unregisterAccessibilityButtonCallback(callback)
        accessibilityButtonCallback = null
    }

    private fun toggleBridge() {
        if (isRunning) {
            stopBridge(announce = true)
        } else {
            startBridge()
        }
    }

    private fun startBridge() {
        if (isRunning) return

        isRunning = true
        speak("Visual overlay running.")

        bridgeJob = serviceScope.launch {
            try {
                if (!initializeModelBackend()) {
                    failAndStop(buildUnavailableSpeechMessage())
                    return@launch
                }
                runBridgeLoop()
            } finally {
                withContext(Dispatchers.Main.immediate) {
                    clearOverlayOnMainThread()
                }
                bridgeJob = null
                lastFrameHash = null
            }
        }
    }

    private fun stopBridge(announce: Boolean) {
        isRunning = false
        bridgeJob?.cancel()
        bridgeJob = null
        lastFrameHash = null

        serviceScope.launch(Dispatchers.Main.immediate) {
            clearOverlayOnMainThread()
        }

        if (announce) {
            speak("Visual overlay stopped.")
        }
    }

    private suspend fun runBridgeLoop() {
        while (serviceScope.isActive && isRunning) {
            withContext(Dispatchers.Main.immediate) {
                clearOverlayOnMainThread()
            }
            drainTapChannel()

            val screenshot = captureScreenshotBitmap()
            if (screenshot == null) {
                delay(SCREENSHOT_RETRY_DELAY_MS)
                continue
            }

            val modelBitmap = downscaleBitmap(screenshot, MODEL_MAX_DIMENSION_PX)
            if (modelBitmap !== screenshot) {
                screenshot.recycle()
            }

            val frameHash = sampleFrameHash(modelBitmap)
            if (frameHash == lastFrameHash) {
                modelBitmap.recycle()
                delay(UNCHANGED_FRAME_DELAY_MS)
                continue
            }
            lastFrameHash = frameHash
            val nodeSnapshot = captureNodeSnapshot()

            val json = try {
                requestElementsJson(modelBitmap, nodeSnapshot)
            } catch (exception: GenAiException) {
                modelBitmap.recycle()
                Log.e(LOG_TAG, "Gemini generateContent failed with errorCode=${exception.errorCode}", exception)
                if (exception.errorCode == GenAiException.ErrorCode.BACKGROUND_USE_BLOCKED) {
                    failAndStop("Gemini Nano blocked while app is backgrounded. Visual bridge stopped.")
                    return
                }
                if (activeModelBackend == ModelBackend.AICORE && shouldFallbackToGemma(exception)) {
                    val switched = initializeGemmaFallback("AICore runtime failure ${exception.errorCode}")
                    if (switched) {
                        continue
                    }
                }
                delay(INFERENCE_RETRY_DELAY_MS)
                continue
            } catch (t: Throwable) {
                modelBitmap.recycle()
                Log.e(LOG_TAG, "Gemini generateContent failed", t)
                if (activeModelBackend == ModelBackend.AICORE && shouldFallbackToGemma(t)) {
                    val switched = initializeGemmaFallback("AICore runtime failure")
                    if (switched) {
                        continue
                    }
                }
                delay(INFERENCE_RETRY_DELAY_MS)
                continue
            }

            modelBitmap.recycle()

            val elements = parseElements(json)
            val augmentedElements = filterAugmentingElements(elements, nodeSnapshot)
            if (augmentedElements.isEmpty()) {
                delay(NO_ELEMENT_DELAY_MS)
                continue
            }

            withContext(Dispatchers.Main.immediate) {
                renderOverlay(augmentedElements)
            }

            val tapCenter = withTimeoutOrNull(OVERLAY_WAIT_MS) { tapChannel.receive() }
            if (tapCenter != null && isRunning) {
                withContext(Dispatchers.Main.immediate) {
                    clearOverlayOnMainThread()
                }
                dispatchTap(tapCenter)
                delay(AFTER_TAP_DELAY_MS)
            }
        }
    }

    private suspend fun initializeModelBackend(): Boolean {
        if (ensureAICoreModelAvailable()) {
            activeModelBackend = ModelBackend.AICORE
            Log.i(LOG_TAG, "Using AICore Prompt model backend")
            return true
        }
        return initializeGemmaFallback("AICore Prompt unavailable")
    }

    private suspend fun initializeGemmaFallback(trigger: String): Boolean {
        val modelPath = resolveGemmaModelPath()
        if (modelPath == null) {
            lastGenAiUnavailableReason =
                "AICore Prompt is unavailable and no Gemma model was found. " +
                    "Place gemma-3n-e2b-it-int4.task in $GEMMA_PRIMARY_MODEL_DIR_HINT"
            Log.w(LOG_TAG, "Gemma fallback not initialized: model path missing after $trigger")
            return false
        }

        return try {
            val inference = createGemmaInference(modelPath)
            gemmaInference?.close()
            gemmaInference = inference
            activeGemmaModelPath = modelPath
            activeModelBackend = ModelBackend.GEMMA3N
            lastGenAiUnavailableReason = null
            Log.i(LOG_TAG, "Using Gemma3n fallback backend at modelPath=$modelPath (trigger=$trigger)")
            true
        } catch (t: Throwable) {
            Log.e(LOG_TAG, "Gemma fallback initialization failed", t)
            lastGenAiUnavailableReason =
                "AICore Prompt is unavailable and Gemma fallback initialization failed. ${t.message.orEmpty()}"
            false
        }
    }

    private fun createGemmaInference(modelPath: String): LlmInference {
        val optionsBuilder = LlmInference.LlmInferenceOptions.builder()
            .setModelPath(modelPath)
            .setMaxTokens(GEMMA_MAX_TOKENS)
            .setMaxNumImages(1)
            .setMaxTopK(1)
        return try {
            val gpuOptions = optionsBuilder
                .setPreferredBackend(LlmInference.Backend.GPU)
                .build()
            LlmInference.createFromOptions(this, gpuOptions)
        } catch (gpuError: Throwable) {
            Log.w(LOG_TAG, "Gemma GPU backend failed, retrying on CPU", gpuError)
            val cpuOptions = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelPath)
                .setMaxTokens(GEMMA_MAX_TOKENS)
                .setMaxNumImages(1)
                .setMaxTopK(1)
                .setPreferredBackend(LlmInference.Backend.CPU)
                .build()
            LlmInference.createFromOptions(this, cpuOptions)
        }
    }

    private fun resolveGemmaModelPath(): String? {
        for (candidate in gemmaModelCandidates()) {
            if (candidate.isFile && candidate.canRead()) {
                return candidate.absolutePath
            }
        }
        return null
    }

    private fun gemmaModelCandidates(): List<File> {
        val names = listOf(
            "gemma-3n-e2b-it-int4.task",
            "gemma-3n-E2B-it-int4.task",
            "gemma-3n-e4b-it-int4.task",
        )
        val candidates = mutableListOf<File>()
        val appInternal = File(filesDir, "models")
        val appExternal = getExternalFilesDir(null)?.let { File(it, "models") }
        for (name in names) {
            candidates.add(File(appInternal, name))
            if (appExternal != null) {
                candidates.add(File(appExternal, name))
            }
        }
        return candidates
    }

    private suspend fun ensureAICoreModelAvailable(): Boolean {
        return try {
            val status = generativeModel.checkStatus()
            Log.i(LOG_TAG, "Gemini checkStatus result=$status")
            when (status) {
                FeatureStatus.AVAILABLE -> {
                    lastGenAiUnavailableReason = null
                    true
                }
                FeatureStatus.DOWNLOADABLE -> {
                    val downloaded = downloadGeminiIfNeeded()
                    if (downloaded) {
                        val postDownloadStatus = generativeModel.checkStatus()
                        Log.i(LOG_TAG, "Gemini checkStatus after download=$postDownloadStatus")
                        if (postDownloadStatus == FeatureStatus.AVAILABLE) {
                            lastGenAiUnavailableReason = null
                            true
                        } else {
                            lastGenAiUnavailableReason =
                                "AI Core download completed but status is ${statusName(postDownloadStatus)}."
                            false
                        }
                    } else {
                        if (lastGenAiUnavailableReason == null) {
                            lastGenAiUnavailableReason =
                                "AI Core model files are not downloaded yet."
                        }
                        false
                    }
                }
                FeatureStatus.DOWNLOADING -> {
                    val becameAvailable = waitForExistingDownload()
                    if (becameAvailable) {
                        lastGenAiUnavailableReason = null
                        true
                    } else {
                        if (lastGenAiUnavailableReason == null) {
                            lastGenAiUnavailableReason = "AI Core model download is still in progress."
                        }
                        false
                    }
                }
                FeatureStatus.UNAVAILABLE -> {
                    lastGenAiUnavailableReason =
                        "Gemini Prompt API is unavailable on this device or configuration."
                    false
                }
                else -> {
                    lastGenAiUnavailableReason =
                        "AI Core reported status ${statusName(status)}."
                    false
                }
            }
        } catch (t: Throwable) {
            Log.e(LOG_TAG, "Gemini checkStatus failed", t)
            lastGenAiUnavailableReason = availabilityReasonFromThrowable(t)
            false
        }
    }

    private suspend fun downloadGeminiIfNeeded(): Boolean {
        return try {
            withTimeoutOrNull(DOWNLOAD_WAIT_TIMEOUT_MS) {
                generativeModel.download().collect { status ->
                    when (status) {
                        is DownloadStatus.DownloadStarted -> {
                            Log.i(LOG_TAG, "Gemini download started")
                        }
                        is DownloadStatus.DownloadProgress -> {
                            Log.i(
                                LOG_TAG,
                                "Gemini download progress bytes=${status.totalBytesDownloaded}",
                            )
                        }
                        DownloadStatus.DownloadCompleted -> {
                            Log.i(LOG_TAG, "Gemini download completed")
                        }
                        is DownloadStatus.DownloadFailed -> {
                            Log.e(LOG_TAG, "Gemini download failed", status.e)
                            lastGenAiUnavailableReason = availabilityReasonFromThrowable(status.e)
                        }
                    }
                }
                true
            } ?: false
        } catch (t: Throwable) {
            Log.e(LOG_TAG, "Gemini download invocation failed", t)
            lastGenAiUnavailableReason = availabilityReasonFromThrowable(t)
            false
        }
    }

    private suspend fun waitForExistingDownload(): Boolean {
        val start = System.currentTimeMillis()
        while (System.currentTimeMillis() - start < DOWNLOAD_WAIT_TIMEOUT_MS) {
            val status = try {
                generativeModel.checkStatus()
            } catch (t: Throwable) {
                Log.e(LOG_TAG, "Gemini checkStatus during download failed", t)
                lastGenAiUnavailableReason = availabilityReasonFromThrowable(t)
                return false
            }
            if (status == FeatureStatus.AVAILABLE) {
                return true
            }
            if (status == FeatureStatus.UNAVAILABLE) {
                lastGenAiUnavailableReason = "Gemini Prompt API remained unavailable after waiting."
                return false
            }
            delay(DOWNLOAD_POLL_INTERVAL_MS)
        }
        lastGenAiUnavailableReason = "Timed out waiting for AI Core model download."
        return false
    }

    private suspend fun failAndStop(message: String) {
        isRunning = false
        withContext(Dispatchers.Main.immediate) {
            clearOverlayOnMainThread()
        }
        speak(message)
    }

    private suspend fun captureScreenshotBitmap(): Bitmap? = suspendCancellableCoroutine { continuation ->
        takeScreenshot(Display.DEFAULT_DISPLAY, mainExecutor, object : TakeScreenshotCallback {
            override fun onSuccess(screenshot: ScreenshotResult) {
                val hardwareBuffer = screenshot.hardwareBuffer
                try {
                    val wrapped = Bitmap.wrapHardwareBuffer(hardwareBuffer, screenshot.colorSpace)
                    if (wrapped == null) {
                        if (continuation.isActive) continuation.resume(null)
                        return
                    }
                    val softwareBitmap = if (wrapped.config == Bitmap.Config.HARDWARE) {
                        val copied = wrapped.copy(Bitmap.Config.ARGB_8888, false)
                        wrapped.recycle()
                        copied
                    } else {
                        wrapped
                    }
                    if (continuation.isActive) {
                        continuation.resume(softwareBitmap)
                    } else {
                        softwareBitmap.recycle()
                    }
                } catch (_: Throwable) {
                    if (continuation.isActive) continuation.resume(null)
                } finally {
                    hardwareBuffer.close()
                }
            }

            override fun onFailure(errorCode: Int) {
                if (continuation.isActive) continuation.resume(null)
            }
        })
    }

    private suspend fun requestElementsJson(bitmap: Bitmap, nodeSnapshot: NodeSnapshot): String {
        val prompt = buildModelPrompt(nodeSnapshot)
        return when (activeModelBackend) {
            ModelBackend.AICORE -> requestElementsFromAICore(bitmap, prompt)
            ModelBackend.GEMMA3N -> requestElementsFromGemma(bitmap, prompt)
        }
    }

    private suspend fun requestElementsFromAICore(bitmap: Bitmap, promptText: String): String {
        val prompt = TextPart(promptText)
        val image = ImagePart(bitmap)

        val builder = GenerateContentRequest.Builder(image, prompt)
        builder.temperature = 0f
        builder.topK = 1
        builder.candidateCount = 1
        builder.maxOutputTokens = 768
        val request = builder.build()

        val response = generativeModel.generateContent(request)
        val text = response.candidates.firstOrNull()?.text?.trim().orEmpty()
        return stripMarkdownCodeFence(text)
    }

    private suspend fun requestElementsFromGemma(bitmap: Bitmap, promptText: String): String {
        val inference = gemmaInference
            ?: throw IllegalStateException("Gemma fallback selected but not initialized.")

        return withContext(Dispatchers.Default) {
            val graphOptions = GraphOptions.builder()
                .setEnableVisionModality(true)
                .setEnableAudioModality(false)
                .setIncludeTokenCostCalculator(false)
                .build()
            val sessionOptions = LlmInferenceSession.LlmInferenceSessionOptions.builder()
                .setTopK(1)
                .setTopP(1.0f)
                .setTemperature(0.0f)
                .setGraphOptions(graphOptions)
                .build()
            val session = LlmInferenceSession.createFromOptions(inference, sessionOptions)
            try {
                val mpImage = BitmapImageBuilder(bitmap).build()
                try {
                    session.addImage(mpImage)
                } finally {
                    mpImage.close()
                }
                session.addQueryChunk(promptText)
                val response = session.generateResponse().trim()
                stripMarkdownCodeFence(response)
            } finally {
                session.close()
            }
        }
    }

    private fun captureNodeSnapshot(): NodeSnapshot {
        val root = rootInActiveWindow ?: return NodeSnapshot(emptyList(), emptyList())
        val labeled = mutableListOf<GroundTruthNode>()
        val unlabeled = mutableListOf<GroundTruthNode>()
        try {
            collectGroundTruthNodes(root, labeled, unlabeled)
        } finally {
            recycleNode(root)
        }
        return NodeSnapshot(
            labeled = dedupeGroundTruthNodes(labeled),
            unlabeled = dedupeGroundTruthNodes(unlabeled),
        )
    }

    private fun collectGroundTruthNodes(
        node: AccessibilityNodeInfo,
        labeled: MutableList<GroundTruthNode>,
        unlabeled: MutableList<GroundTruthNode>,
    ) {
        val bounds = Rect()
        node.getBoundsInScreen(bounds)
        if (!bounds.isEmpty && isInteractable(node)) {
            val label = extractNodeLabel(node)
            val descriptor = GroundTruthNode(
                bounds = Rect(bounds),
                label = label,
                className = node.className?.toString().orEmpty(),
            )
            if (label.isNullOrEmpty()) {
                unlabeled.add(descriptor)
            } else {
                labeled.add(descriptor)
            }
        }

        for (index in 0 until node.childCount) {
            val child = node.getChild(index) ?: continue
            try {
                collectGroundTruthNodes(child, labeled, unlabeled)
            } finally {
                recycleNode(child)
            }
        }
    }

    private fun dedupeGroundTruthNodes(nodes: List<GroundTruthNode>): List<GroundTruthNode> {
        if (nodes.isEmpty()) return emptyList()
        val output = ArrayList<GroundTruthNode>(nodes.size)
        val seen = HashSet<String>(nodes.size)
        for (node in nodes) {
            val key = "${node.bounds.left}:${node.bounds.top}:${node.bounds.right}:${node.bounds.bottom}:${node.label}:${node.className}"
            if (seen.add(key)) {
                output.add(node)
            }
        }
        return output
    }

    private fun isInteractable(node: AccessibilityNodeInfo): Boolean {
        if (node.isClickable || node.isLongClickable || node.isFocusable || node.isContextClickable) {
            return true
        }
        return node.actionList.any {
            it.id == AccessibilityNodeInfo.AccessibilityAction.ACTION_CLICK.id ||
                it.id == AccessibilityNodeInfo.AccessibilityAction.ACTION_LONG_CLICK.id
        }
    }

    private fun extractNodeLabel(node: AccessibilityNodeInfo): String? {
        val values = listOf(
            node.contentDescription,
            node.text,
            node.hintText,
            node.stateDescription,
            node.tooltipText,
        )
        return values.firstNotNullOfOrNull { raw ->
            val text = raw?.toString()?.trim().orEmpty()
            text.takeIf { it.isNotEmpty() }
        }
    }

    @Suppress("DEPRECATION")
    private fun recycleNode(node: AccessibilityNodeInfo) {
        try {
            node.recycle()
        } catch (_: Throwable) {
            // Ignore pooled node recycle failures.
        }
    }

    private fun parseElements(rawJson: String): List<OverlayElement> {
        return try {
            val parsed = JsonParser.parseString(rawJson)
            if (!parsed.isJsonArray) return emptyList()

            val array = parsed.asJsonArray
            val results = ArrayList<OverlayElement>(array.size())
            for (entry in array) {
                if (!entry.isJsonObject) continue
                val obj = entry.asJsonObject

                val labelElement = obj.get("label")
                if (labelElement == null || !labelElement.isJsonPrimitive) continue
                val label = labelElement.asString.trim()
                if (label.isEmpty()) continue

                val bboxElement = obj.get("bbox")
                if (bboxElement == null || !bboxElement.isJsonArray) continue
                val bboxArray = bboxElement.asJsonArray
                if (bboxArray.size() != 4) continue

                val coords = readBoundingBox(bboxArray) ?: continue
                val normalized = normalizeBoundingBox(coords)
                results.add(OverlayElement(label = label, bbox = normalized))
            }
            results
        } catch (_: Throwable) {
            emptyList()
        }
    }

    private fun readBoundingBox(bboxArray: JsonArray): IntArray? {
        val out = IntArray(4)
        for (index in 0 until 4) {
            val value = bboxArray[index]
            if (!value.isJsonPrimitive || !value.asJsonPrimitive.isNumber) {
                return null
            }
            out[index] = value.asInt
        }
        return out
    }

    private fun normalizeBoundingBox(input: IntArray): IntArray {
        var ymin = input[0].coerceIn(0, 1000)
        var xmin = input[1].coerceIn(0, 1000)
        var ymax = input[2].coerceIn(0, 1000)
        var xmax = input[3].coerceIn(0, 1000)

        if (ymax <= ymin) {
            if (ymin >= 1000) ymin = 999
            ymax = ymin + 1
        }
        if (xmax <= xmin) {
            if (xmin >= 1000) xmin = 999
            xmax = xmin + 1
        }
        return intArrayOf(ymin, xmin, ymax, xmax)
    }

    private fun renderOverlay(elements: List<OverlayElement>) {
        clearOverlayOnMainThread()

        val screenBounds = windowManager.currentWindowMetrics.bounds
        val screenWidth = screenBounds.width().coerceAtLeast(1)
        val screenHeight = screenBounds.height().coerceAtLeast(1)

        for (element in elements) {
            val rect = normalizedToScreenRect(element.bbox, screenWidth, screenHeight)
            if (rect.isEmpty) continue

            val center = PointF(rect.exactCenterX(), rect.exactCenterY())
            val overlay = View(this).apply {
                setBackgroundColor(Color.TRANSPARENT)
                contentDescription = element.label
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_YES
                isClickable = true
                isFocusable = true
                setOnClickListener {
                    tapChannel.trySend(center)
                }
            }

            val params = WindowManager.LayoutParams(
                rect.width(),
                rect.height(),
                WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                    WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS or
                    WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL,
                PixelFormat.TRANSLUCENT,
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = rect.left
                y = rect.top
                title = "VaisionOverlayElement"
            }

            try {
                windowManager.addView(overlay, params)
                overlayViews.add(overlay)
            } catch (_: Throwable) {
                // Skip invalid or overlapping windows.
            }
        }
    }

    private fun filterAugmentingElements(
        elements: List<OverlayElement>,
        nodeSnapshot: NodeSnapshot,
    ): List<OverlayElement> {
        if (elements.isEmpty()) return emptyList()
        val screenBounds = windowManager.currentWindowMetrics.bounds
        val screenWidth = screenBounds.width().coerceAtLeast(1)
        val screenHeight = screenBounds.height().coerceAtLeast(1)
        val labeledRects = nodeSnapshot.labeled.map { it.bounds }
        val acceptedElements = mutableListOf<OverlayElement>()
        val acceptedRects = mutableListOf<Rect>()

        for (element in elements) {
            val candidateRect = normalizedToScreenRect(
                element.bbox,
                screenWidth,
                screenHeight,
                enforceMinTouchTarget = false,
            )
            if (candidateRect.isEmpty) continue
            if (isRedundantWithLabeledNode(candidateRect, labeledRects)) continue

            val isDuplicate = acceptedElements.indices.any { index ->
                val overlap = overlapFraction(candidateRect, acceptedRects[index])
                overlap >= MODEL_DUPLICATE_OVERLAP &&
                    acceptedElements[index].label.equals(element.label, ignoreCase = true)
            }
            if (isDuplicate) continue

            acceptedElements.add(element)
            acceptedRects.add(candidateRect)
        }
        return acceptedElements
    }

    private fun isRedundantWithLabeledNode(candidateRect: Rect, labeledRects: List<Rect>): Boolean {
        if (labeledRects.isEmpty()) return false
        val centerX = candidateRect.centerX()
        val centerY = candidateRect.centerY()
        return labeledRects.any { labeledRect ->
            labeledRect.contains(centerX, centerY) ||
                overlapFraction(candidateRect, labeledRect) >= GROUND_TRUTH_REDUNDANT_OVERLAP
        }
    }

    private fun overlapFraction(first: Rect, second: Rect): Float {
        val left = maxOf(first.left, second.left)
        val top = maxOf(first.top, second.top)
        val right = minOf(first.right, second.right)
        val bottom = minOf(first.bottom, second.bottom)
        val intersectionWidth = (right - left).coerceAtLeast(0)
        val intersectionHeight = (bottom - top).coerceAtLeast(0)
        if (intersectionWidth == 0 || intersectionHeight == 0) return 0f
        val intersectionArea = intersectionWidth * intersectionHeight
        val baseArea = minOf(first.width() * first.height(), second.width() * second.height())
            .coerceAtLeast(1)
        return intersectionArea / baseArea.toFloat()
    }

    private fun clearOverlayOnMainThread() {
        val iterator = overlayViews.iterator()
        while (iterator.hasNext()) {
            val view = iterator.next()
            try {
                windowManager.removeViewImmediate(view)
            } catch (_: Throwable) {
                // View already detached.
            }
            iterator.remove()
        }
    }

    private suspend fun dispatchTap(center: PointF) {
        val clamped = clampToDisplay(center)
        val gesturePath = Path().apply { moveTo(clamped.x, clamped.y) }
        val stroke = GestureDescription.StrokeDescription(gesturePath, 0, TAP_DURATION_MS)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()

        suspendCancellableCoroutine { continuation ->
            val started = dispatchGesture(gesture, object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    if (continuation.isActive) continuation.resume(Unit)
                }

                override fun onCancelled(gestureDescription: GestureDescription?) {
                    if (continuation.isActive) continuation.resume(Unit)
                }
            }, null)

            if (!started) {
                if (continuation.isActive) continuation.resume(Unit)
            }
        }
    }

    private fun clampToDisplay(point: PointF): PointF {
        val screen = windowManager.currentWindowMetrics.bounds
        val maxX = (screen.width() - 1).coerceAtLeast(0)
        val maxY = (screen.height() - 1).coerceAtLeast(0)
        return PointF(
            point.x.coerceIn(0f, maxX.toFloat()),
            point.y.coerceIn(0f, maxY.toFloat()),
        )
    }

    private fun normalizedToScreenRect(
        bbox: IntArray,
        screenWidth: Int,
        screenHeight: Int,
        enforceMinTouchTarget: Boolean = true,
    ): Rect {
        var top = (bbox[0] / 1000f * screenHeight).roundToInt().coerceIn(0, screenHeight - 1)
        var left = (bbox[1] / 1000f * screenWidth).roundToInt().coerceIn(0, screenWidth - 1)
        var bottom = (bbox[2] / 1000f * screenHeight).roundToInt().coerceIn(1, screenHeight)
        var right = (bbox[3] / 1000f * screenWidth).roundToInt().coerceIn(1, screenWidth)

        if (bottom <= top) bottom = (top + 1).coerceAtMost(screenHeight)
        if (right <= left) right = (left + 1).coerceAtMost(screenWidth)

        var width = right - left
        var height = bottom - top

        if (enforceMinTouchTarget && width < minTouchTargetPx) {
            val needed = minTouchTargetPx - width
            left = (left - needed / 2).coerceAtLeast(0)
            right = (left + minTouchTargetPx).coerceAtMost(screenWidth)
            left = (right - minTouchTargetPx).coerceAtLeast(0)
            width = right - left
        }

        if (enforceMinTouchTarget && height < minTouchTargetPx) {
            val needed = minTouchTargetPx - height
            top = (top - needed / 2).coerceAtLeast(0)
            bottom = (top + minTouchTargetPx).coerceAtMost(screenHeight)
            top = (bottom - minTouchTargetPx).coerceAtLeast(0)
            height = bottom - top
        }

        if (width <= 0 || height <= 0) return Rect()
        return Rect(left, top, right, bottom)
    }

    private fun downscaleBitmap(source: Bitmap, maxDimension: Int): Bitmap {
        val largest = max(source.width, source.height)
        if (largest <= maxDimension) return source

        val scale = maxDimension / largest.toFloat()
        val newWidth = (source.width * scale).roundToInt().coerceAtLeast(1)
        val newHeight = (source.height * scale).roundToInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(source, newWidth, newHeight, true)
    }

    private fun sampleFrameHash(bitmap: Bitmap): Int {
        val sampleSize = 16
        val sample = Bitmap.createScaledBitmap(bitmap, sampleSize, sampleSize, true)
        val pixels = IntArray(sampleSize * sampleSize)
        sample.getPixels(pixels, 0, sampleSize, 0, 0, sampleSize, sampleSize)
        if (sample !== bitmap) {
            sample.recycle()
        }

        var hash = 1
        for (index in pixels.indices step 4) {
            hash = 31 * hash + pixels[index]
        }
        return hash
    }

    private fun drainTapChannel() {
        while (tapChannel.tryReceive().isSuccess) {
            // Drain stale events.
        }
    }

    private fun speak(text: String) {
        if (!ttsReady) return
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, "visual_bridge_tts")
    }

    private fun buildUnavailableSpeechMessage(): String {
        val reason = lastGenAiUnavailableReason
        val setup = "Update Android AI Core. For fallback, push gemma-3n model to $GEMMA_PRIMARY_MODEL_DIR_HINT"
        return if (reason.isNullOrBlank()) {
            "No compatible on-device model available. $setup. Visual bridge stopped."
        } else {
            "$reason $setup. Visual bridge stopped."
        }
    }

    private fun shouldFallbackToGemma(t: Throwable): Boolean {
        if (t is GenAiException) {
            return t.errorCode == 606 ||
                t.errorCode == GenAiException.ErrorCode.NOT_AVAILABLE ||
                t.errorCode == GenAiException.ErrorCode.NEEDS_SYSTEM_UPDATE ||
                t.errorCode == GenAiException.ErrorCode.AICORE_INCOMPATIBLE
        }
        val message = t.message.orEmpty().lowercase(Locale.US)
        return message.contains("feature_not_found") ||
            message.contains("aicore") ||
            message.contains("not available")
    }

    private fun availabilityReasonFromThrowable(t: Throwable): String {
        if (t is GenAiException) {
            if (t.errorCode == 606) {
                return "AI Core feature missing (error 606 feature not found)."
            }
            if (t.errorCode == GenAiException.ErrorCode.NEEDS_SYSTEM_UPDATE) {
                return "AI Core requires a system update."
            }
            if (t.errorCode == GenAiException.ErrorCode.NOT_AVAILABLE) {
                return "AI Core reports the feature is not available on this build."
            }
            return "AI Core error code ${t.errorCode}."
        }
        return "AI Core check failed."
    }

    private fun statusName(status: Int): String {
        return when (status) {
            FeatureStatus.AVAILABLE -> "AVAILABLE"
            FeatureStatus.DOWNLOADABLE -> "DOWNLOADABLE"
            FeatureStatus.DOWNLOADING -> "DOWNLOADING"
            FeatureStatus.UNAVAILABLE -> "UNAVAILABLE"
            else -> status.toString()
        }
    }

    private fun stripMarkdownCodeFence(raw: String): String {
        var cleaned = raw.trim()
        if (cleaned.startsWith("```")) {
            cleaned = cleaned.removePrefix("```json").removePrefix("```").trim()
            if (cleaned.endsWith("```")) {
                cleaned = cleaned.removeSuffix("```").trim()
            }
        }
        return cleaned
    }

    private fun buildModelPrompt(nodeSnapshot: NodeSnapshot): String {
        val screenBounds = windowManager.currentWindowMetrics.bounds
        val screenWidth = screenBounds.width().coerceAtLeast(1)
        val screenHeight = screenBounds.height().coerceAtLeast(1)

        val labeledSummary = nodeSnapshot.labeled
            .take(MAX_GROUND_TRUTH_NODES_IN_PROMPT)
            .joinToString(separator = "\n") { node ->
                val bbox = toNormalizedBbox(node.bounds, screenWidth, screenHeight)
                "- label=\"${node.label}\" bbox=[${bbox[0]},${bbox[1]},${bbox[2]},${bbox[3]}]"
            }
            .ifEmpty { "- none" }

        val unlabeledSummary = nodeSnapshot.unlabeled
            .take(MAX_GROUND_TRUTH_NODES_IN_PROMPT)
            .joinToString(separator = "\n") { node ->
                val bbox = toNormalizedBbox(node.bounds, screenWidth, screenHeight)
                "- class=\"${node.className}\" bbox=[${bbox[0]},${bbox[1]},${bbox[2]},${bbox[3]}]"
            }
            .ifEmpty { "- none" }

        return """
            $MODEL_PROMPT_BASE
            Use the provided accessibility node tree as ground truth where present.
            Do not return elements that already have useful accessibility labels in the ground truth list.
            Prioritize:
            1) Unlabeled or weakly-described controls already in the node tree.
            2) Interactable controls visible in the image but missing from the node tree.
            Screen metrics: width=$screenWidth height=$screenHeight.
            Ground truth labeled interactables:
            $labeledSummary
            Ground truth unlabeled interactables:
            $unlabeledSummary
        """.trimIndent()
    }

    private fun toNormalizedBbox(bounds: Rect, screenWidth: Int, screenHeight: Int): IntArray {
        val width = screenWidth.coerceAtLeast(1)
        val height = screenHeight.coerceAtLeast(1)
        val ymin = ((bounds.top.toFloat() / height) * 1000f).roundToInt().coerceIn(0, 1000)
        val xmin = ((bounds.left.toFloat() / width) * 1000f).roundToInt().coerceIn(0, 1000)
        val ymax = ((bounds.bottom.toFloat() / height) * 1000f).roundToInt().coerceIn(0, 1000)
        val xmax = ((bounds.right.toFloat() / width) * 1000f).roundToInt().coerceIn(0, 1000)
        return intArrayOf(ymin, xmin, ymax, xmax)
    }

    private data class OverlayElement(
        val label: String,
        val bbox: IntArray,
    )

    private data class GroundTruthNode(
        val bounds: Rect,
        val label: String?,
        val className: String,
    )

    private data class NodeSnapshot(
        val labeled: List<GroundTruthNode>,
        val unlabeled: List<GroundTruthNode>,
    )

    private enum class ModelBackend {
        AICORE,
        GEMMA3N,
    }

    private companion object {
        private const val LOG_TAG = "VaisionBridge"
        private const val MODEL_MAX_DIMENSION_PX = 1080
        private const val SCREENSHOT_RETRY_DELAY_MS = 120L
        private const val INFERENCE_RETRY_DELAY_MS = 180L
        private const val NO_ELEMENT_DELAY_MS = 140L
        private const val UNCHANGED_FRAME_DELAY_MS = 120L
        private const val OVERLAY_WAIT_MS = 850L
        private const val AFTER_TAP_DELAY_MS = 40L
        private const val TAP_DURATION_MS = 24L
        private const val DOWNLOAD_WAIT_TIMEOUT_MS = 120_000L
        private const val DOWNLOAD_POLL_INTERVAL_MS = 1_500L
        private const val GEMMA_MAX_TOKENS = 1024
        private const val GEMMA_PRIMARY_MODEL_DIR_HINT =
            "/sdcard/Android/data/com.example.vaision/files/models/"
        private const val MAX_GROUND_TRUTH_NODES_IN_PROMPT = 60
        private const val GROUND_TRUTH_REDUNDANT_OVERLAP = 0.55f
        private const val MODEL_DUPLICATE_OVERLAP = 0.80f

        private const val MODEL_PROMPT_BASE = """
            You are a visual accessibility parser for Android screenshots.
            When describing visual content, be as descriptive as possible, without adding any fluff or summarizing.
            Return only a strict JSON array with no markdown and no extra text.
            Each array item must use this exact schema:
            {"label":"descriptive accessible label","bbox":[ymin,xmin,ymax,xmax]}
            bbox values must be integers normalized from 0 to 1000.
            Include only interactable UI elements that a user can tap or activate.
        """
    }
}
