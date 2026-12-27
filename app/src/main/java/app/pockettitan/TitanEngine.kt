package app.pockettitan

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Our own engine (src/main/cpp). It always answers greedily, like LiteRT-LM does by default for this model.
 * [shaders] is a file it may create: the programs compiled for this GPU, so that later starts are faster.
 */
class TitanEngine(model: File, recipe: ByteArray, shaders: File) : ChatEngine {
    private val lock = Any()
    private var handle = 0L // guarded by lock where stop() could meet close()
    private var maxTokens = Int.MAX_VALUE
    private var onText: (String, Int) -> Unit = { _, _ -> }
    override var lastDetails = ""
        private set

    init {
        check(recipeFits(recipe, model.length(), RandomAccessFile(model, "r").use { f -> ByteArray(HEADER).also(f::readFully) })) {
            "The custom engine only knows one Gemma 4 E4B file, and this is another one."
        }
        handle = open(model.path.toByteArray(), recipe, shaders.path.toByteArray())
    }

    override fun newChat(greedy: Boolean, maxTokens: Int?) {
        this.maxTokens = maxTokens ?: Int.MAX_VALUE
        reset(handle)
    }

    override fun ask(prompt: String, onText: (String, Int) -> Unit): Speed {
        this.onText = onText
        val (tokens, first, decode, passes) = run(handle, prompt.trim().toByteArray(), maxTokens)
        lastDetails = "%.2f tokens per pass".format((tokens - 1) / passes)
        return Speed((tokens - 1).toInt().coerceAtLeast(0), first, decode) // the first token is not part of the decode time
    }

    override fun warmUp() = warmUp(handle)

    override fun drawing(yes: Boolean) = synchronized(lock) { if (handle != 0L) drawing(handle, yes) }

    override fun stop() = synchronized(lock) { if (handle != 0L) cancel(handle) }

    override fun close() = synchronized(lock) { if (handle != 0L) free(handle); handle = 0L }

    @Suppress("unused") // called from jni.cc
    private fun onBytes(text: ByteArray, tokens: Int) = onText(String(text), tokens)

    private external fun open(model: ByteArray, recipe: ByteArray, shaders: ByteArray): Long
    private external fun reset(handle: Long)
    private external fun run(handle: Long, prompt: ByteArray, maxTokens: Int): DoubleArray
    private external fun warmUp(handle: Long): Double
    private external fun drawing(handle: Long, yes: Boolean)
    private external fun cancel(handle: Long)
    private external fun free(handle: Long)

    companion object {
        init { System.loadLibrary("titan") }
        const val HEADER = 16384
    }
}

/** The recipe holds file positions, so it must belong to exactly this model file: same size, same header. */
fun recipeFits(recipe: ByteArray, modelSize: Long, header: ByteArray): Boolean {
    if (recipe.size < 52) return false
    val b = ByteBuffer.wrap(recipe).order(ByteOrder.LITTLE_ENDIAN)
    return b.getLong(12) == modelSize && recipe.copyOfRange(20, 52).contentEquals(MessageDigest.getInstance("SHA-256").digest(header))
}
