"""Derive the dashboard measurements from an NCBI genomic FASTA package.

Run with: python scripts/analyze_genomes.py /path/to/ncbi_dataset.zip
Outputs are atomic JSON and CSV writes in public/data and public/downloads.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 1_000_000
FEATURES = ['Length (Mb)', 'GC (%)', 'Ambiguous bases (%)', 'Window GC SD']
SELECTION = {
    'GCF_011075055.1': ('Alphonso', 'Reference · 2020'),
    'GCA_054083085.1': ('Alphonso', 'Haplotype 1 · 2025'),
    'GCA_054083075.1': ('Alphonso', 'Haplotype 2 · 2025'),
    'GCA_016746415.1': ('Tommy Atkins', 'Reference · 2021'),
    'GCA_020138855.1': ('Amrapali', 'Assembly 3.0 · 2021'),
    'GCA_021014495.2': ('Amrapali', 'Neelum paternal · 2026'),
    'GCA_021014955.2': ('Amrapali', 'Dashehari maternal · 2026'),
}


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')))
    temporary.replace(path)


def counts(sequence):
    canonical = sum(sequence.count(base) for base in (b'A', b'C', b'G', b'T'))
    gc = sequence.count(b'G') + sequence.count(b'C')
    return canonical, gc


def quartiles(values):
    return [float(x) for x in np.percentile(values, [0, 25, 50, 75, 100])]


def record_metrics(header, sequence):
    match = re.search(r'(?:chromosome\s+|linkage group\s+LG)0*(\d+)\b', header, re.I)
    if not match or any(term in header.lower() for term in ['unplaced', 'unlocalized', 'scaffold']):
        return None
    canonical, gc_count = counts(sequence)
    if not canonical:
        raise ValueError('Numbered chromosome has no A/C/G/T bases')
    windows = []
    for start in range(0, len(sequence), WINDOW_SIZE):
        chunk = sequence[start:start + WINDOW_SIZE]
        called, gc = counts(chunk)
        windows.append({
            'start': start + 1, 'end': start + len(chunk),
            'gc': 100 * gc / called if called else None,
            'called': called, 'ambiguous': len(chunk) - called,
        })
    gc_values = [w['gc'] for w in windows if w['gc'] is not None]
    return {
        'number': int(match[1]), 'record': header[1:].split()[0],
        'bp': len(sequence), 'gc': 100 * gc_count / canonical,
        'called': canonical, 'gcCount': gc_count,
        'ambiguous': len(sequence) - canonical,
        'ambiguousPct': 100 * (len(sequence) - canonical) / len(sequence),
        'windowSd': float(np.std(gc_values, ddof=1)) if len(gc_values) > 1 else 0,
        'windows': windows,
    }


def analyze_fasta(source):
    header = None
    sequence = bytearray()
    chromosomes = []
    total_bp = total_called = total_gc = record_count = 0
    checksum = hashlib.sha256()

    def finish():
        nonlocal total_bp, total_called, total_gc, record_count
        if header is None:
            return
        if not sequence:
            raise ValueError('Empty FASTA record')
        called, gc = counts(sequence)
        total_bp += len(sequence)
        total_called += called
        total_gc += gc
        record_count += 1
        chromosome = record_metrics(header, sequence)
        if chromosome:
            chromosomes.append(chromosome)

    for line in source:
        checksum.update(line)
        if line.startswith(b'>'):
            finish()
            header = line.decode().strip()
            sequence.clear()
        else:
            if header is None and line.strip():
                raise ValueError('Sequence before FASTA header')
            sequence.extend(line.strip().upper())
    finish()
    chromosomes.sort(key=lambda c: c['number'])
    if [c['number'] for c in chromosomes] != list(range(1, 21)):
        raise ValueError('Expected exactly one numbered chromosome/LG for each of 1–20')
    return chromosomes, {
        'bp': total_bp, 'called': total_called, 'gcCount': total_gc,
        'records': record_count, 'fastaSha256': checksum.hexdigest(),
    }


def summarize(chromosomes):
    lengths = np.array([c['bp'] / 1e6 for c in chromosomes])
    gc = np.array([c['gc'] for c in chromosomes])
    slope = stats.linregress(lengths, gc)
    feature_columns = [lengths, gc,
        np.array([c['ambiguousPct'] for c in chromosomes]),
        np.array([c['windowSd'] for c in chromosomes])]
    correlation = []
    for left in feature_columns:
        row = []
        for right in feature_columns:
            value = None
            if np.ptp(left) and np.ptp(right):
                value = float(stats.spearmanr(left, right).statistic)
            row.append(value)
        correlation.append(row)
    ranked = sorted(chromosomes, key=lambda c: -c['bp'])
    total = sum(c['bp'] for c in chromosomes)
    cumulative = np.cumsum([c['bp'] for c in ranked])
    n50_index = int(np.searchsorted(cumulative, total / 2))
    called = sum(c['called'] for c in chromosomes)
    return {
        'span': total, 'gc': 100 * sum(c['gcCount'] for c in chromosomes) / called,
        'ambiguous': total - called, 'medianMb': float(np.median(lengths)),
        'lengthFiveNumber': quartiles(lengths), 'gcFiveNumber': quartiles(gc),
        'rho': float(stats.spearmanr(lengths, gc).statistic),
        'regression': {'slope': float(slope.slope), 'intercept': float(slope.intercept),
                       'rSquared': float(slope.rvalue ** 2)},
        'featureCorrelation': correlation,
        'rankedCumulative': [{'rank': i + 1, 'chromosome': c['number'], 'bp': c['bp'],
            'cumulativeBp': int(cumulative[i]), 'percent': 100 * int(cumulative[i]) / total}
            for i, c in enumerate(ranked)],
        'recordN50': ranked[n50_index]['bp'], 'recordL50': n50_index + 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    assemblies = []
    with zipfile.ZipFile(args.archive) as archive:
        metadata = {}
        with archive.open('ncbi_dataset/data/assembly_data_report.jsonl') as source:
            for line in source:
                item = json.loads(line)
                metadata[item['accession']] = item
        members = {n.split('/')[-2]: n for n in archive.namelist() if n.endswith('_genomic.fna')}
        for accession, (cultivar, version_label) in SELECTION.items():
            entry = metadata[accession]
            info = entry['assemblyInfo']
            with archive.open(members[accession]) as source:
                chromosomes, totals = analyze_fasta(source)
            assemblies.append({
                'accession': accession, 'cultivar': cultivar, 'versionLabel': version_label,
                'name': info['assemblyName'], 'releaseDate': info.get('releaseDate'),
                'biosample': info.get('biosample', {}).get('accession'),
                'level': info['assemblyLevel'], 'chromosomes': chromosomes,
                'summary': summarize(chromosomes), 'wholeFasta': totals,
            })
            print(accession, '20 numbered sequences', flush=True)
    provenance = {
        'source': 'NCBI Datasets', 'taxon': 29780, 'windowBp': WINDOW_SIZE,
        'libraries': {'numpy': np.__version__, 'scipy': scipy.__version__},
        'features': FEATURES, 'assemblyCount': len(assemblies),
        'chromosomeCount': sum(len(a['chromosomes']) for a in assemblies),
        'archiveBytes': args.archive.stat().st_size,
        'population': 'Numbered chromosomes and linkage groups 1–20. Unplaced scaffolds and organelles excluded.',
        'independence': 'Chromosomes and windows describe each reference assembly. They are not independent cultivar replicates.',
    }
    for folder in ['public/data', 'public/downloads']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    write_json(ROOT / 'public/data/genomes.json', {'assemblies': assemblies, 'provenance': provenance})
    with (ROOT / 'public/downloads/chromosomes.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['assembly', 'cultivar', 'chromosome_or_LG', 'sequence_accession', 'length_bp',
                         'gc_percent', 'ambiguous_bp', 'gc_window_sd'])
        for assembly in assemblies:
            for c in assembly['chromosomes']:
                writer.writerow([assembly['accession'], assembly['cultivar'], c['number'], c['record'],
                                 c['bp'], c['gc'], c['ambiguous'], c['windowSd']])
    with (ROOT / 'public/downloads/windows.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['assembly', 'sequence_accession', 'start_1based', 'end_inclusive', 'gc_percent', 'called_bp', 'ambiguous_bp'])
        for assembly in assemblies:
            for c in assembly['chromosomes']:
                for w in c['windows']:
                    writer.writerow([assembly['accession'], c['record'], w['start'], w['end'], w['gc'], w['called'], w['ambiguous']])
    write_json(ROOT / 'public/downloads/provenance.json', provenance)


if __name__ == '__main__':
    main()
