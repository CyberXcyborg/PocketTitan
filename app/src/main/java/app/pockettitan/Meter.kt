package app.pockettitan

import kotlin.math.exp
import kotlin.math.roundToInt

/** How fast an answer comes right now: an average in which the last second counts most. */
class Meter {
    private var tokens = 0
    private var time = 0L
    private var shown = 0L
    private var sum = 0.0
    private var weight = 0.0

    /** For the metal: starts cold and gets to 1 at 60 tokens per second. */
    var heat = 0f
        private set

    /** Takes the number of tokens so far. Returns what to show, but no wild guess from the first words, and nothing faster than people can read. */
    fun add(total: Int, now: Long = System.nanoTime()): String? {
        if (time == 0L) {
            tokens = total
            time = now
            shown = now
            if (total == 0) heat = .3f
            return "Answering"
        }
        if (total == 0) return null // Google's engine does not count
        val seconds = maxOf(now - time, 1) / 1e9
        val old = exp(-seconds / .8)
        sum = sum * old + (total - tokens) / seconds * (1 - old)
        weight = weight * old + 1 - old
        heat = (sum / 60).toFloat().coerceIn(0f, 1f)
        tokens = total
        time = now
        if (now - shown < 500_000_000) return null
        shown = now
        return "${(sum / weight).roundToInt()} tokens per second"
    }
}
