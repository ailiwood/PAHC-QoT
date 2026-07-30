# Data Sources and Acquisition

## Primary: Fraunhofer HHI Experimental WDM Dataset

- **Citation**: Santos et al. (2024), JOCN, DOI: 10.1364/JOCN.531788
- **Source**: https://networkdata.hhi.fraunhofer.de/
- **File**: `experimental_dataset_01.zip`
- **Size**: 35.0 GB (compressed)
- **SHA256**: `6c71195cd2a67953897429af239f2ff46f5051b278e231c4409c050900366da5`
- **Contents**: 23 CSV files covering 12,672 EVM measurements
- **License**: Publicly available for research use
- **Access**: Free registration required at networkdata.hhi.fraunhofer.de

## Secondary: Alibaba Production Network Telemetry

- **Citation**: Zhai et al. (2024), JOCN, DOI: 10.1364/JOCN.504549
- **Source**: https://github.com/alibaba/alibaba-cloud-transport-system
- **Contents**: 10,322 pre-FEC BER records, 4 OCH groups
- **License**: Publicly available (open-source)

## Verification

```bash
python scripts/verify_data.py --data-root /path/to/data
```

This script verifies SHA256 checksums and expected row/column counts.

## Important Notes

- The raw HHI data files are NOT redistributed in this repository
- Users must download data directly from the original sources
- After download, place files in the `data/raw/` directory as described in the script
