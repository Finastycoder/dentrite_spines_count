// spine_counter.ijm
// ImageJ Macro for dendritic spine counting in Golgi-stained confocal images
// Runs in Fiji headless mode via: ImageJ-win64.exe --headless --console -macro spine_counter.ijm

setOption("BlackBackground", false);

// Input/output configuration
input_dir = getArgument();
if (input_dir == "") {
    input_dir = getDirectory("Choose input directory with .oir files");
}
output_dir = input_dir + "fiji_results" + File.separator;
File.makeDirectory(output_dir);

// Get list of .oir files
file_list = getFileList(input_dir);

// Process each file
for (i = 0; i < file_list.length; i++) {
    filename = file_list[i];
    if (!endsWith(filename, ".oir")) continue;

    print("========================================");
    print("Processing: " + filename);
    filepath = input_dir + filename;
    basename = replace(filename, ".oir", "");

    // Open the image using Bio-Formats (bundled with Fiji)
    run("Bio-Formats Importer",
        "open=[" + filepath + "] " +
        "autoscale " +
        "color_mode=Grayscale " +
        "view=Hyperstack " +
        "stack_order=XYCZT");

    // Get image properties
    getDimensions(width, height, channels, slices, frames);
    print("  Dimensions: " + width + "x" + height +
          " C=" + channels + " Z=" + slices + " T=" + frames);

    // Duplicate the current slice (first Z) for processing
    title = getTitle();
    selectWindow(title);

    // ---------------------------------------------------
    // Method 1: Difference of Gaussians (DoG) + Find Maxima
    // Good for bright puncta (spine heads) on dark background
    // ---------------------------------------------------

    // Normalize to enhance contrast
    run("Enhance Contrast", "saturated=0.3 normalize");

    // Duplicate for DoG processing
    run("Duplicate...", "title=DoG_" + basename);
    selectWindow("DoG_" + basename);

    // Apply Difference of Gaussians to suppress large structures, highlight puncta
    run("Difference of Gaussians", "sigma1=2 sigma2=8");

    // Threshold for spine-sized objects
    setAutoThreshold("Otsu dark");
    getThreshold(lower, upper);
    // Apply a more lenient threshold for puncta
    run("Threshold...", "threshold=[" + (lower*0.7) + ", 65535]");

    // Find maxima (spine heads)
    run("Find Maxima...", "noise=" + (lower*0.3) + " output=[Point Selection] exclude light");

    // Count and save
    nResults1 = nResults;
    if (nResults1 > 0) {
        spine_table = output_dir + basename + "_spines_maxima.csv";
        saveAs("Results", spine_table);
    }
    print("  Method 1 (Find Maxima): " + nResults1 + " spines detected");
    close("DoG_" + basename);
    selectWindow("Results");
    run("Clear Results");

    // ---------------------------------------------------
    // Method 2: Analyze Particles on thresholded image
    // ---------------------------------------------------
    selectWindow(title);
    run("Duplicate...", "title=Particles_" + basename);
    selectWindow("Particles_" + basename);

    // Apply bandpass filter to extract spine-sized features
    // Filter structures between ~3px and ~25px (spine size range)
    run("Bandpass Filter...", "filter_large=25 filter_small=3 suppress=None tolerance=5 autoscale saturate");

    // Auto-threshold
    setAutoThreshold("Triangle dark");
    getThreshold(t2_lower, t2_upper);
    setThreshold(t2_lower, 65535);

    // Convert to binary mask
    run("Convert to Mask");

    // Watershed to separate touching spines
    run("Watershed");

    // Analyze particles (spines)
    run("Analyze Particles...",
        "size=5-500 " +              // spine area range (px²)
        "circularity=0.20-1.00 " +   // spines vary in shape
        "show=Outlines " +
        "display " +
        "summarize " +
        "add");

    nResults2 = nResults;
    if (nResults2 > 0) {
        // Save particle outlines visualization
        saveAs("PNG", output_dir + basename + "_particles_outlines.png");
        particle_table = output_dir + basename + "_spines_particles.csv";
        saveAs("Results", particle_table);
    }
    print("  Method 2 (Analyze Particles): " + nResults2 + " spines detected");
    close("Particles_" + basename);
    selectWindow("Results");
    run("Clear Results");

    // ---------------------------------------------------
    // Method 3: Skeleton-based detection
    // AnalyzeSkeleton to get dendrite, then detect protrusions
    // ---------------------------------------------------
    selectWindow(title);
    run("Duplicate...", "title=Skel_" + basename);
    selectWindow("Skel_" + basename);

    // Threshold to segment the neuron
    setAutoThreshold("Otsu dark");
    getThreshold(t3_lower, t3_upper);
    setThreshold(t3_lower, 65535);
    run("Convert to Mask");

    // Skeletonize
    run("Skeletonize (2D/3D)");

    // Analyze skeleton
    run("Analyze Skeleton (2D/3D)", "prune=none show");

    print("  Method 3 (Skeleton): skeleton analysis complete");

    // Also detect endpoints (spines often at skeleton tips)
    if (nResults > 0) {
        skeleton_table = output_dir + basename + "_skeleton.csv";
        saveAs("Results", skeleton_table);
    }
    close("Skel_" + basename);
    selectWindow("Results");
    run("Clear Results");

    // Close all windows from this file
    close("*");

    print("  Saved results to: " + output_dir);
    print("");
}

print("ALL DONE - " + file_list.length + " files processed");
run("Quit");
