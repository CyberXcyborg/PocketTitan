package app.pockettitan

import org.junit.Assert.assertEquals
import org.junit.Test

class ModeTest {
    @Test fun fastestFirstAndFailedSkipped() = assertEquals(
        listOf(Mode.CPU_MTP, Mode.GPU, Mode.TITAN, Mode.CPU),
        loadOrder(mapOf(Mode.GPU_MTP to 0f, Mode.GPU to 9f, Mode.CPU_MTP to 12f)))

    @Test fun untestedPhoneStartsWithOurEngine() = assertEquals(Mode.entries.toList(), loadOrder(emptyMap()))

    @Test fun totalWeighsByTokens() =
        assertEquals(10.0, total(listOf(Speed(90, 1.0, 6.0), Speed(10, 1.0, 4.0))).tokensPerSec, 1e-9)

    @Test fun oneSecondEndsWithAWholeWord() {
        val text = "The sky\nis blue because" // 22 letters
        fun cut(speed: Double) = oneSecond(text, Speed(10, 0.0, 10 / speed))
        assertEquals("The sky is", cut(5.0)) // 11 letters
        assertEquals("The sky is blue", cut(8.0)) // 17 letters
        assertEquals("The", cut(.1))
        assertEquals("The sky is blue because", cut(30.0))
        assertEquals("", oneSecond("", Speed(0, 0.0, 0.0)))
    }

    @Test fun theAdviceFitsTheError() {
        fun check(message: String?, says: String) = assertEquals("$says It is still in the text field.", advice(message))
        check("This message is too long.", "This question is too long. Make it shorter, then send it again.")
        check("This chat is full. Start a new one.", "This chat is full. Start a new chat, then send the question again.")
        check("Out of memory", "Out of memory. Start a new chat, then send the question again.")
        for (none in listOf(null, " ")) check(none, "The engine stopped and gave no reason. Start a new chat, then send the question again.")
    }

    @Test fun recipeOnlyFitsItsOwnModel() {
        val header = ByteArray(16384) { it.toByte() }
        val recipe = java.nio.ByteBuffer.allocate(60).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(12, 5000)
            .also { it.position(20) }.put(java.security.MessageDigest.getInstance("SHA-256").digest(header)).array()
        assertEquals(true, recipeFits(recipe, 5000, header))
        assertEquals(false, recipeFits(recipe, 5001, header))
        assertEquals(false, recipeFits(recipe, 5000, header.copyOf().also { it[9] = 1 }))
        assertEquals(false, recipeFits(ByteArray(10), 5000, header))
    }
}
