package app.pockettitan

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CodeTest {
    @Test fun knowsDrawings() {
        for (it in listOf("┌────┐", "+--+--+", "+====+", " id | name\n----+------", "| a | b |\n| :--- | ---: |", "  |------ SYN ------>  |"))
            assertTrue(it, isDrawing(it))
    }

    @Test fun codeIsNoDrawing() {
        for (it in listOf("-h|--help) usage ;;", "<!-- a note -->", "if (a || --n == 0) i--;", "├── main.py  # start", "-- | a note", "run: |-", "a + --b"))
            assertFalse(it, isDrawing(it))
    }

    /** "~" stands behind each sign where a line may end. */
    private fun check(marked: String) {
        val line = marked.replace("~", "")
        assertEquals(marked, StringBuilder(line).apply { for (i in places(line).reversed()) insert(i + 1, '~') }.toString())
    }

    @Test fun linesEndAtGoodPlaces() {
        check("""print(~is_strong(~"weak").~message) # Fails""")
        check("""if not re.~search(~r"[!@#(),.a?\":{}|<>]", password):""")
        check("""total += item.price * f(x) * (1 - item.discount)""")
        check("""print(f"Test 1 (right): {check_simple(~'Secret(1)', values[~0],~3.14159265)}")""")
        check("""text = clean(~"not.closed(yet""")
    }

    /** What stands between "«" and "»" is a comment. */
    private fun comment(marked: String, language: String = "") {
        val code = marked.replace(Regex("[«»]"), "")
        val out = StringBuilder(code)
        for (r in comments(Code(0, language, code)).toList().reversed()) out.insert(r.last + 1, '»').insert(r.first, '«')
        assertEquals(marked, out.toString())
    }

    @Test fun findsComments() {
        comment("«# one»\nx = 1«  # two»\n«    #!three»")
        comment("int x;« // one»\n«/* two\n * three */»\nint y;")
        comment("«<!-- one -->»<p>\n«-- two»")
        comment("«/* not closed yet\nx»")
    }

    @Test fun codeIsNoComment() {
        for (it in listOf("#include <a>\n#define B 1", "#menu { color: #fff }", "print(\"a # b\")", "url = 'http://a.b'", "rm -rf build/*", "i--; --j;"))
            comment(it)
        comment("half = a // b\n// c", "python")
    }
}
