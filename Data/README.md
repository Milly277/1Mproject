Calculation data

This directory contains Bo.csv and Br.csv calculation-result tables and the Dimer01 and Dimer02 datasets distributed as split ZIP archives.

Bo.csv and Br.csv contain molecule identifiers, SMILES, PM7 and ZINDO calculation status, HOMO and LUMO energies, orbital gaps, the first three ZINDO excited-state energies and oscillator strengths, ML predictions, timing information, and atom counts.

Energy values are reported in eV, and oscillator strengths are dimensionless. ML is the mean predicted TDDFT-level excitation energy across ten models. Range is the standard deviation of those predictions, not a maximum-minus-minimum range. The tables do not include separate TDDFT reference-result columns.

To extract Dimer01, download Dimer01.z01, Dimer01.z02, and Dimer01.zip into the same directory and open Dimer01.zip with 7-Zip or WinRAR. Follow the same procedure for Dimer02. Keep all parts together and do not rename them.

Use molecule identifiers to match records across datasets, and verify structural correspondence before comparing calculation methods. The Data.zip archive under scripts contains the CSV extraction helper rather than these datasets.
