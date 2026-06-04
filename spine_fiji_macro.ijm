// spine_fiji_macro.ijm
// ImageJ Macro for dendritic spine detection in Golgi-stained confocal images
// Usage: ImageJ-win64.exe --headless --console -macro spine_fiji_macro.ijm <tiff_dir>
//
// Uses Difference of Gaussians + Find Maxima to detect spine heads as bright puncta.

setOption("BlackBackground", false);
run("Set Measurements...", "area mean min centroid perimeter shape integrated redirect=None decimal=3");

input_dir = getArgument();
if (input_dir == "" || input_dir == "null") {
    exit("No input directory provided");
}
// Ensure trailing separator
if (!endsWith(input_dir, File.separator)) {
    input_dir = input_dir + File.separator;
}

output_dir = input_dir + "fiji_results" + File.separator;
File.makeDirectory(output_dir);

print("Input:  " + input_dir);
print("Output: " + output_dir);

file_list = getFileList(input_dir);
n_files = 0;

for (i = 0; i < file_list.length; i++) {
    filename = file_list[i];
    if (!endsWith(filename, ".tif") && !endsWith(filename, ".tiff"))
        continue;

    n_files++;
    filepath = input_dir + filename;
    basename = replace(filename, ".tif", "");
    basename = replace(basename, ".tiff", "");

    print("\n[" + n_files + "] Processing: " + filename);

    // Open TIFF
    open(filepath);
    title = getTitle();

    // Enhance contrast
    run("Enhance Contrast", "saturated=0.3 normalize process_all");

    // ---------------------------------------------------
    // Method 1: Find Maxima on smoothed image
    // Best for bright spine heads on darker dendrite
    // ---------------------------------------------------
    selectWindow(title);
    run("Duplicate...", "title=" + basename + "_maxima");
    selectWindow(basename + "_maxima");

    // Gaussian smoothing to reduce noise (spine heads ~3-10px)
    run("Gaussian Blur...", "sigma=2 stack");

    // Find maxima - output to Results table for headless compatibility
    run("Find Maxima...", "noise=15 output=List exclude light");

    // Count maxima from Results table
    nMaxima = nResults;
    if (nMaxima > 0) {
        saveAs("Results", output_dir + basename + "_maxima.csv");
    }
    print("  Find Maxima: " + nMaxima + " spine candidates");
    close(basename + "_maxima");
    selectWindow("Results");
    run("Clear Results");

    // ---------------------------------------------------
    // Method 2: Analyze Particles after threshold
    // ---------------------------------------------------
    selectWindow(title);
    run("Duplicate...", "title=" + basename + "_particles");
    selectWindow(basename + "_particles");

    // Laplacian to enhance edges
    run("Bandpass Filter...", "filter_large=30 filter_small=2 suppress=None tolerance=5 autoscale saturate");
    run("Enhance Contrast", "saturated=0.3 normalize");

    // Auto threshold using Triangle method (good for punctate structures)
    setAutoThreshold("Triangle dark");
    getThreshold(t_lower, t_upper);
    setThreshold(t_lower * 0.8, 65535);

    run("Convert to Mask");
    run("Watershed");

    run("Analyze Particles...",
        "size=3-300 " +
        "circularity=0.20-1.00 " +
        "show=Nothing " +
        "display " +
        "summarize " +
        "add");

    nParticles = nResults;
    if (nParticles > 0) {
        saveAs("Results", output_dir + basename + "_particles.csv");
    }
    print("  Analyze Particles: " + nParticles + " objects");

    close(basename + "_particles");
    selectWindow("Results");
    run("Clear Results");

    // ---------------------------------------------------
    // Method 3: Difference of Gaussians thresholding
    // ---------------------------------------------------
    selectWindow(title);
    run("Duplicate...", "title=" + basename + "_dog");
    selectWindow(basename + "_dog");

    // DoG: remove low-frequency background and high-frequency noise
    run("Difference of Gaussians", "sigma1=1.5 sigma2=8");
    run("Enhance Contrast", "saturated=0.3 normalize");

    // Threshold and count
    setAutoThreshold("Otsu dark");
    getThreshold(dog_lower, dog_upper);
    setThreshold(dog_lower, 65535);

    run("Convert to Mask");
    run("Watershed");

    run("Analyze Particles...",
        "size=3-300 " +
        "circularity=0.15-1.00 " +
        "show=Nothing " +
        "display " +
        "summarize " +
        "add");

    nDog = nResults;
    if (nDog > 0) {
        saveAs("Results", output_dir + basename + "_dog.csv");
    }
    print("  DoG + Particles: " + nDog + " objects");

    close(basename + "_dog");
    selectWindow("Results");
    run("Clear Results");
    close(title);
}

// Print summary
print("\n========================================");
print("PROCESSING COMPLETE");
print("Total files processed: " + n_files);
print("Results saved to: " + output_dir);
print("Files:");
file_list2 = getFileList(output_dir);
for (j = 0; j < file_list2.length; j++) {
    print("  " + file_list2[j]);
}

run("Quit");
