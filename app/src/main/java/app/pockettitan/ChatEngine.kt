package app.pockettitan

/** Something that runs the model. Call everything except [stop] from one background thread; calls block. */
interface ChatEngine : AutoCloseable {
    /** Numbers of the last answer for the log. */
    val lastDetails: String
    fun newChat(greedy: Boolean = false, maxTokens: Int? = null)
    /** [onText] gets each new piece of the answer and the number of tokens so far, 0 if this engine does not count them. */
    fun ask(prompt: String, onText: (String, Int) -> Unit): Speed
    /** Keeps the GPU busy for a moment. Returns how many seconds that took, 0 if this engine does not use the GPU. */
    fun warmUp() = 0.0
    /** Say true while the screen moves: the GPU then has room for drawing, and the answer comes a little slower. */
    fun drawing(yes: Boolean) {}
    fun stop()
}
