package app.pockettitan

import android.os.Bundle
import android.view.View
import android.view.ViewGroup
import android.view.WindowInsets
import android.widget.EditText
import android.widget.TextView
import java.io.File
import kotlin.math.roundToInt

/**
 * The app with a pretend engine, to look at every state on an emulator. What it takes from the intent:
 * tap: the start of what to tap; then: another one, 3 s later; ask: questions to send, with | between them; draft: text to leave in the
 * input, with the keyboard open; loading: an engine needs so many ms to load;
 * hold: stop writing after so many letters and wait, -1 already before the first; rate: tokens per second;
 * fail: "missing", "load", "own" (only our engine), "first" (all of them, once), "later" (all after the first), "answer", "none" (before the first word), "full", "long" or "test".
 */
class PreviewActivity : MainActivity() {
    private val fail by lazy { intent.getStringExtra("fail") }
    private var created = 0

    override fun onCreate(state: Bundle?) {
        getSharedPreferences("speed", MODE_PRIVATE).edit().clear().commit()
        File(getExternalFilesDir(null), "model.litertlm").run { if (fail == "missing") delete() else createNewFile() }
        super.onCreate(state)
        val content = findViewById<View>(android.R.id.content)
        fun all(v: View): List<View> = listOf(v) + if (v is ViewGroup) (0 until v.childCount).flatMap { all(v.getChildAt(it)) } else emptyList()
        fun tap(label: String) { // as soon as it is there
            all(content).find { it.isClickable && ((it as? TextView)?.text ?: it.contentDescription ?: "").startsWith(label) }?.performClick() ?: content.postDelayed({ tap(label) }, 200)
        }
        content.post {
            val input = all(content).filterIsInstance<EditText>().first()
            intent.getStringExtra("tap")?.let(::tap)
            val questions = intent.getStringExtra("ask").orEmpty().split('|').filter { it.isNotEmpty() }
            fun next(i: Int) {
                if (i < questions.size) { input.setText(questions[i]); tap("Send"); content.postDelayed({ next(i + 1) }, 1500) }
                else intent.getStringExtra("draft")?.let {
                    input.setText(it)
                    input.setSelection(it.length)
                    input.requestFocus()
                    input.windowInsetsController?.show(WindowInsets.Type.ime())
                }
            }
            next(0)
            intent.getStringExtra("then")?.let { content.postDelayed({ tap(it) }, 3000) }
        }
    }

    override fun create(mode: Mode): ChatEngine {
        Thread.sleep(intent.getIntExtra("loading", 0).toLong())
        val before = created++
        if (fail == "load" || fail == "own" && mode == Mode.TITAN || fail == "first" && before < Mode.entries.size || fail == "later" && before > 0)
            error("The GPU has not enough free memory.")
        return Pretend(mode, intent.getFloatExtra("rate", 41f), intent.getIntExtra("hold", Int.MAX_VALUE), fail)
    }
}

/** Writes sample answers at the speed of a real engine, a few tokens at a time. */
private class Pretend(mode: Mode, rate: Float, private val hold: Int, private val fail: String?) : ChatEngine {
    private val broken = fail == "test" && mode == Mode.GPU
    private val rate = when (mode) { Mode.TITAN -> rate; Mode.GPU_MTP -> 14.9f; Mode.GPU -> 11.2f; Mode.CPU_MTP -> 8.1f; Mode.CPU -> 6.3f }
    private val counts = mode == Mode.TITAN
    private var test = false
    @Volatile private var stopped = false
    override val lastDetails = "pretend"

    override fun newChat(greedy: Boolean, maxTokens: Int?) { test = greedy }

    override fun ask(prompt: String, onText: (String, Int) -> Unit): Speed {
        stopped = false
        if (test) { // in no time, except where a picture of the running test is wanted
            check(!broken) { "This engine does not run on this phone." }
            if (hold < 0 && !counts) pause(Long.MAX_VALUE)
            val text = SAMPLES.last().second
            onText(text, 0)
            val tokens = (text.length / LETTERS).roundToInt()
            return Speed(tokens, .5, tokens / rate.toDouble())
        }
        when (fail) {
            "none" -> error("")
            "full" -> { pause(4000); error("This chat is full. Start a new one.") } // when the draft is there
            "long" -> error("This message is too long.")
        }
        val text = SAMPLES.first { (word, _) -> word in prompt }.second
        if (hold < 0) pause(Long.MAX_VALUE) else pause(600)
        val step = 3 // tokens in one pass, as our engine does on average
        var at = 0
        val start = System.nanoTime()
        var tokens = 1
        while (at < text.length && !stopped) {
            if (at >= hold) { if (fail == "answer") error("") else pause(Long.MAX_VALUE); break }
            val to = minOf(at + (step * LETTERS).roundToInt(), text.length)
            onText(text.substring(at, to), if (counts) tokens else 0)
            at = to
            tokens += step
            pause((1000 * (tokens - 1) / rate).toLong() - (System.nanoTime() - start) / 1_000_000)
        }
        return Speed(tokens, .6, (tokens / rate).toDouble())
    }

    private fun pause(ms: Long) {
        val end = System.nanoTime() / 1_000_000 + minOf(ms, 600_000)
        while (!stopped && System.nanoTime() / 1_000_000 < end) Thread.sleep(5)
    }

    override fun stop() { stopped = true }
    override fun close() = Unit

    private companion object {
        const val LETTERS = 4.4 // of a token, in English
        /** The answer to a question is the first one whose word is in it. The last one fits all. */
        val SAMPLES = listOf(
            "titanium" to """
                Hot titanium takes oxygen from the air. The oxygen makes a thin, clear layer on the metal, and **the thickness of this layer decides the color**.

                ## How a clear layer makes color

                Light bounces off the top of the layer and also off the metal under it. The two parts meet again on the way to your eye. Some colors get stronger, others cancel out.

                The hotter the metal, the thicker the layer. At about 300 °C you see a pale gold. A little hotter, it turns purple, and then blue. This is called *thin film interference*, the same effect that makes a soap bubble shine.
            """,
            "password" to """
                A strong password is long and mixes different kinds of characters. This function checks both.

                ## What it checks

                1. **Length.** At least 12 characters.
                2. **Letters and digits.** One capital letter and one digit.
                3. **Signs.** One character that is not a letter or a digit, like `!` or `_`.

                ```python
                def is_strong(password: str) -> bool:
                    # True if the password is hard to guess
                    checks = [
                        len(password) >= 12,
                        any(c.isupper() for c in password),
                        any(c.isdigit() for c in password),
                        not password.isalnum(),
                    ]
                    return all(checks)
                ```

                Call it with `is_strong("Blue-River-42")`.
            """,
            "TCP" to """
                Both move data between two devices. TCP makes sure that everything arrives. UDP does not wait.

                | Protocol | Connection | Order | Lost packets | Used for |
                |---|---|---|---|---|
                | **TCP** | Opened first, closed at the end | Always kept | Sent again | Websites, email, files |
                | **UDP** | None | Can change | Stay lost, unless the app asks again | Calls, games, live video |
                | **QUIC** | Opened first, with fewer steps | Kept in each stream | Sent again | HTTP/3 |

                Choose TCP when every byte counts. Choose UDP when late data is worse than lost data.
            """,
            "planets" to """
                | Planet | Diameter | Moons | Temperature | Atmosphere | Discovered |
                |---|---|---|---|---|---|
                | **Mercury** | 4,879 km | None | 167 °C on average | Almost none | Prehistoric |
                | **Neptune** | 49,528 km | 16 | -200 °C | Hydrogen, helium, methane | 1846 |
            """,
            "dinners" to """
                1. **Fried rice.** Use cold rice from the day before. Fry two eggs first, then add the rice.
                2. **Rice soup with egg.** Cook the rice until it is soft and stir in a beaten egg.
                3. **Omelette with rice.** Fill it with warm rice and tomato sauce.
            """,
            "learn" to """
                Learning a language takes time, but **a little every day** beats one long evening a week. Here is a plan that works for most people, with the reasons behind it.

                ### 1. Choose what you learn first

                *   **Common words:** The first 1,000 words cover about *80 percent* of everyday speech.
                    *   Learn them in short sentences, not alone.
                    *   Say each one aloud.
                *   **Sounds:** Listen before you read. Your ear needs a few weeks.

                ### 2. Make it a habit

                1.  Pick a fixed time, for example right after breakfast.

                    Ten minutes are enough at the start. Do not add more in the first week.
                2.  Write down three new words.
                    *   One noun
                    *   One verb
                3.  Use an app, or `anki --deck german --new 10` on a computer.

                > The best plan is the one you still follow in three months. If you miss a day, start again the next morning.

                ---

                ### How much you forget

                The share that you remember after ${'$'}t${'$'} days is about:

                ${'$'}${'$'}R = e^{-\frac{t}{S}}${'$'}${'$'}

                | Method | Good for | Weak point |
                |---|---|---|
                | **Flash cards** | Words you forget | Connection-oriented learning is missing |
                | **Talking** | Speaking freely | Needs a partner, see [italki](https://www.italki.com) |
                | `podcasts` | Listening | Too fast for beginners |

                #### What to do next

                Start today with five words. Which language do you want to learn, and how much time do you have each day?
            """,
            "server" to """
                Here is a small server in Go. It counts its visitors.

                ```go
                package main

                import "net/http"

                func main() {
                	visits := 0 // since the start
                	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
                		visits++
                		fmt.Fprintf(w, "You are visitor number %d. Thank you for coming to this page!", visits)
                	})
                }
                ```

                The browser can ask it with `fetch`:

                ```javascript
                /* Shows the number
                 * on the page. */
                const answer = await fetch("/visits?from=page&format=json", { method: "GET", headers: { Accept: "application/json" } });
                const { visits } = await answer.json();
                document.querySelector("#visits").textContent = `Visitors so far: ${'$'}{visits}`;
                ```

                ### How the parts talk

                ```
                ┌───────────┐   GET /visits   ┌────────────┐   SQL   ┌──────────┐
                │  Browser  │ ──────────────> │   Server   │ ──────> │ Database │
                │           │ <────────────── │            │ <────── │          │
                └───────────┘   {"visits":1}  └────────────┘         └──────────┘
                ```

                Run it with:

                ```bash
                go run main.go
                ```
            """,
            "градове" to """
                | Град | Држава | Становници | Река |
                |---|---|---|---|
                | **Београд** | Србија | око 1,7 милиона | Дунав и Сава |
                | **Нови Сад** | Србија | око 370.000 | Дунав |
                | **Беч** | Аустрија | око 2 милиона | Дунав |

                *Напомена:* бројеви су **приближни**.

                | | Donau | Save |
                |---|---|---|
                | Länge | 2.850 km | 990 km |
                | Mündung | Schwarzes Meer | Donau, in Belgrad |
            """,
            "титан" to """
                Врео титан узима кисеоник из ваздуха. На металу настаје танак, провидан слој, а **дебљина тог слоја одређује боју**.

                Beim Erhitzen wächst eine dünne Oxidschicht. Ihre *Größe* bestimmt die Farbe.
            """,
            "landlord" to """
                Dear Mr. Keller,

                Thank you for your letter about the new rent from March. I have lived in this flat for four years and I would like to stay.

                An increase of 18 percent is a lot for me. Please tell me how you came to this number.
            """,
            "Donau" to "Eine Gesellschaft, die Dampfschiffe auf der Donau fahren ließ.",
            "Hi" to "Hello. What do you want to know?",
            "" to "The sky is blue because air scatters blue light much more than red light. Sunlight looks white, but it is a mix of all colors. When it enters the air, it hits tiny molecules of nitrogen and oxygen. They send the blue part in all directions, so you see blue wherever you look.",
        ).map { (word, text) -> word to text.trimIndent() }
    }
}
