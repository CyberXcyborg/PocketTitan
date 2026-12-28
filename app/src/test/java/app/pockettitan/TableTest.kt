package app.pockettitan

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class TableTest {
    private fun check(least: List<Float>, want: List<Float>, room: Float, vararg widths: Float) =
        assertArrayEquals(widths, columnWidths(least, want, room).toFloatArray(), .01f)

    @Test fun shortColumnsGetAllAndLongOnesShareTheRest() = check(listOf(5f, 8f, 7f), listOf(8f, 40f, 60f), 40f, 8f, 16f, 16f)
    @Test fun aSmallTableStaysSmall() = check(listOf(3f, 4f), listOf(6f, 9f), 40f, 6f, 9f)
    @Test fun noColumnGetsLessThanItNeeds() = check(listOf(5f, 20f, 5f), listOf(30f, 30f, 30f), 36f, 8f, 20f, 8f)
    @Test fun isWiderThanTheRoomOnlyIfItMust() = check(listOf(20f, 20f), listOf(50f, 50f), 30f, 20f, 20f)

    /** A table whose longest words need [need] at size 1. */
    private fun step(need: Float, room: Float, from: Int = 0) = tableStep(from, room) { need * TABLE_STEPS[it].size }

    @Test fun lettersGetSmallerUntilTheWordsFit() {
        assertEquals(0, step(18f, 340f)) // needs 270 of 272
        assertEquals(1, step(20f, 340f))
        assertEquals(2, step(25f, 340f)) // the small ones may fill the room
        assertEquals(3, step(28f, 340f))
        assertEquals(TABLE_STEPS.size, step(30f, 340f)) // a list
    }
    @Test fun lettersNeverGetLargerAgain() = assertEquals(2, step(5f, 340f, from = 2))
}
