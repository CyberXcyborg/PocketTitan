plugins { id("com.android.application") }

/** -Ppreview: a debug build for the emulator with a pretend engine, to look at the screen. See tools/screens.sh. */
val preview = providers.gradleProperty("preview").isPresent

android {
    namespace = "app.pockettitan"
    ndkVersion = "30.0.16248370"
    compileSdk { version = release(37) { minorApiLevel = 2 } }
    defaultConfig {
        applicationId = "app.pockettitan"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += if (preview) "x86_64" else "arm64-v8a" }
    }
    if (preview) sourceSets.getByName("debug") {
        kotlin.directories.add("src/preview/java")
        manifest.srcFile("src/preview/AndroidManifest.xml")
    } else externalNativeBuild { cmake { path = file("src/main/cpp/CMakeLists.txt"); version = "3.22.1+" } }
    androidResources { noCompress += "ttf" } // so that Android reads the fonts from the file and not from a copy in memory
    buildFeatures { buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
    testImplementation("junit:junit:4.13.2")
}
