"""Batch run spine density on all tiff files."""
import json
from pathlib import Path
import statistics
import numpy as np
from spine_density import process_single_file

input_dir = Path("tiff_output")
output_dir = Path("spine_density_results")
output_dir.mkdir(parents=True, exist_ok=True)

params = {
    'bg_radius': 50,
    'min_protrusion': 3,
    'max_protrusion': 30,
    'min_distance': 6,
    'noise_level': 80,
}
files = sorted(input_dir.glob("*.tif"))
print(f"Processing {len(files)} files...")
print(f"Pixel scale: 4.8272 px/um\n")

results = []
for f in files:
    r = process_single_file(f, output_dir, params)
    results.append(r)

# Build summary
summary = []
for r in results:
    summary.append({
        'file': r['file'],
        'spine_count': r['spine_count'],
        'dendrite_length_skel_um': r['dendrite_length_skel_um'],
        'dendrite_length_areal_um': r['dendrite_length_areal_um'],
        'dendrite_length_est_um': r['dendrite_length_est_um'],
        'spine_density_skel_per_100um': r['spine_density_skel_per_100um'],
        'spine_density_areal_per_100um': r['spine_density_areal_per_100um'],
        'spine_density_est_per_100um': r['spine_density_est_per_100um'],
    })

with open(output_dir / "density_summary.json", 'w') as f:
    json.dump(summary, f, indent=2)

# Print report
PX_PER_UM = 4.8272

print()
print("=" * 100)
print(f"{'File':<40} {'Spines':>6} {'Skel_um':>8} {'Areal_um':>9} {'Est_um':>8} {'/100um':>8}")
print("-" * 100)

total_sp = 0
total_sk = 0.0
total_ar = 0.0
for s in summary:
    sc = s['spine_count']
    sk = s['dendrite_length_skel_um']
    ar = s['dendrite_length_areal_um']
    es = s['dendrite_length_est_um']
    d100 = s['spine_density_est_per_100um']
    total_sp += sc
    total_sk += sk
    total_ar += ar
    print(f"{s['file']:<40} {sc:>6} {sk:>8.0f} {ar:>9.0f} {es:>8.0f} {d100:>8.1f}")

print("-" * 100)
est_total_len = (total_sk + total_ar) / 2
print(f"{'TOTAL':<40} {total_sp:>6} {total_sk:>8.0f} {total_ar:>9.0f} {est_total_len:>8.0f} {total_sp*100/est_total_len:>8.1f}")

# By region
print()
print("BY BRAIN REGION")
print("-" * 60)
for region in ['CA1', 'CA3', 'DG']:
    rd = [s for s in summary if region in s['file']]
    if rd:
        n = len(rd)
        sp = [s['spine_count'] for s in rd]
        dens = [s['spine_density_est_per_100um'] for s in rd]
        m_sp = statistics.mean(sp)
        m_dens = statistics.mean(dens)
        sem = statistics.stdev(dens) / np.sqrt(n) if n > 1 else 0
        print(f"  {region}: n={n}, spines={m_sp:.0f}, density={m_dens:.1f} +/- {sem:.1f}/100um (SEM)")

print(f"\nAll results saved to: {output_dir}")
