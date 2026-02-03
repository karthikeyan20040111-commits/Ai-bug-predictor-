"""
Generate sample defect prediction dataset for testing.

Creates a synthetic NASA/PROMISE-style dataset with code metrics.
"""

import csv
import random
import numpy as np

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)

# Generate 500 samples
n_samples = 500

# Column names (PROMISE-style)
columns = [
    'loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e',
    'b', 't', 'lOCode', 'lOComment', 'lOBlank', 'uniq_Op', 'uniq_Opnd',
    'total_Op', 'total_Opnd', 'branchCount', 'defects'
]

print("Generating sample dataset...")

# Generate data
data = []
for i in range(n_samples):
    # Decide if defective (20% defect rate)
    is_defective = random.random() < 0.2
    
    if is_defective:
        # Defective modules tend to have higher complexity
        loc = random.randint(100, 500)
        vg = random.randint(10, 50)  # Cyclomatic complexity
        evg = random.randint(5, 30)
        ivg = random.randint(5, 25)
    else:
        # Clean modules tend to be simpler
        loc = random.randint(10, 200)
        vg = random.randint(1, 15)
        evg = random.randint(1, 10)
        ivg = random.randint(1, 8)
    
    # Other Halstead metrics
    n = random.randint(50, 200)
    v = random.uniform(100, 1000)
    l = random.uniform(0.1, 2.0)
    d = random.uniform(5, 50)
    i = random.uniform(10, 100)
    e = random.uniform(1000, 50000)
    b = random.uniform(0.01, 0.5)
    t = random.uniform(50, 3000)
    
    # LOC metrics
    locode = int(loc * 0.7)
    locomment = int(loc * 0.2)
    loblank = int(loc * 0.1)
    
    # Operator/operand counts
    uniq_op = random.randint(10, 50)
    uniq_opnd = random.randint(10, 50)
    total_op = random.randint(50, 300)
    total_opnd = random.randint(50, 300)
    branchcount = vg - 1  # Typically VG - 1
    
    row = [
        loc, vg, evg, ivg, n, v, l, d, i, e, b, t,
        locode, locomment, loblank, uniq_op, uniq_opnd,
        total_op, total_opnd, branchcount, 'true' if is_defective else 'false'
    ]
    data.append(row)

# Write to CSV
output_file = 'data/raw/sample_dataset.csv'

with open(output_file, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(columns)
    writer.writerows(data)

print(f"✓ Generated {n_samples} samples")
print(f"✓ Saved to: {output_file}")

# Print statistics
defect_count = sum(1 for row in data if row[-1] == 'true')
print(f"\nDataset statistics:")
print(f"  Total samples: {n_samples}")
print(f"  Defective: {defect_count} ({defect_count/n_samples*100:.1f}%)")
print(f"  Clean: {n_samples - defect_count} ({(n_samples-defect_count)/n_samples*100:.1f}%)")
