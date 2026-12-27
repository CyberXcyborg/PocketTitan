package app.pockettitan

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode
import java.util.concurrent.CountDownLatch

/** Google's LiteRT-LM. */
@OptIn(ExperimentalApi::class)
class TurboEngine(modelPath: String, cacheDir: String, mode: Mode) : ChatEngine {
    private val engine: Engine
    @Volatile private var chat: Conversation? = null
    override var lastDetails = ""
        private set

    init {
        ExperimentalFlags.enableBenchmark = true // needed for real token counts
        engine = Engine(EngineConfig(
            modelPath = modelPath,
            // 4 threads: the small cores added only about 10% RAM speed on the S22 Ultra
            backend = if (mode.gpu) Backend.GPU() else Backend.CPU(4),
            maxNumTokens = 4096,
            cacheDir = cacheDir,
            speculativeDecodingConfig = SpeculativeDecodingConfig(
                if (mode.mtp) SpeculativeDecodingMode.ON else SpeculativeDecodingMode.OFF),
        ))
        try { engine.initialize() } catch (e: Throwable) { engine.close(); throw e }
    }

    override fun newChat(greedy: Boolean, maxTokens: Int?) {
        chat?.close()
        chat = null
        chat = engine.createConversation(ConversationConfig(
            samplerConfig = if (greedy) SamplerConfig(topK = 1, topP = 1.0, temperature = 1.0, seed = 1) else null,
            maxOutputToken = maxTokens,
        ))
    }

    override fun ask(prompt: String, onText: (String, Int) -> Unit): Speed {
        val c = chat ?: error("newChat() first")
        val done = CountDownLatch(1)
        var error: Throwable? = null
        var first = 0L
        val start = System.nanoTime()
        c.sendMessageStream(prompt, object : MessageCallback {
            override fun onMessage(message: Message) {
                if (message.finishReason != null) {
                    lastDetails = message.executorStats?.toString().orEmpty()
                    return
                }
                val text = message.toString()
                if (text.isEmpty()) return
                if (first == 0L) first = System.nanoTime()
                onText(text, 0)
            }
            override fun onDone() = done.countDown()
            override fun onError(throwable: Throwable) { error = throwable; done.countDown() }
        })
        done.await()
        val end = System.nanoTime()
        error?.let { throw it }
        val info = c.getBenchmarkInfo()
        lastDetails = "library=%.1f tok/s %s".format(info.lastDecodeTokensPerSecond, lastDetails)
        if (first == 0L) first = end
        return Speed(info.lastDecodeTokenCount, (first - start) / 1e9, (end - first) / 1e9)
    }

    override fun stop() { chat?.cancelProcess() }

    override fun close() { chat?.close(); chat = null; engine.close() }
}
