/* Link-only stub for libOpenCL.so (probe w3).
 *
 * The NDK ships no libOpenCL.so. Linking directly against the device's
 * /vendor/lib64/libOpenCL.so works, but that file carries DT_NEEDED
 * libcutils.so, which an app namespace cannot resolve. If that file is
 * packaged into the APK under the name libOpenCL.so, the app loader picks it
 * up instead of the vendor one and the whole JNI library fails to load.
 *
 * This stub only exists so the linker has a file with SONAME libOpenCL.so.
 * It exports no OpenCL symbols, so libggml-opencl.so keeps UNDEFINED cl*
 * symbols and resolves them at runtime from /vendor/lib64/libOpenCL.so
 * (registered in /vendor/etc/public.libraries.txt on the target device).
 */
int ondevice_opencl_linkstub_do_not_use;
