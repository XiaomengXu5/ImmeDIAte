// Copyright (c) 2026 Xiaomeng Xu
// Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.
//
// High-throughput .NET 8 Orbitrap Astral `.raw` -> `.csrbin` / `/dev/shm` decoder.
// Implements all v2.1 pre-flight safeguards:
//   1. Explicit `--accept-thermo-license` compliance check
//   2. `!rawFile.InAcquisition && !rawFile.IsError` dual acquisition gate
//   3. `RawFileReaderFactory.CreateThreadManager` + per-thread `CreateThreadAccessor`
//   4. Hybrid FTMS (CentroidStream) -> ASTMS (SegmentedScan) automatic fallback
//   5. Dynamic `[iso_lo, iso_hi]` window discovery (2 Th, 4 Th, variable & overlapping)
//   6. 87-column (`86 + 1` sentinel) `uint16` 16-Da coarse lookup index
//   7. Zero-cost physical telemetry (`MS1 IIT`, `FAIMS CV`, `0.0-0.8 min` background, PEG comb)

using System.Diagnostics;
using System.Globalization;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using ThermoFisher.CommonCore.Data.Business;
using ThermoFisher.CommonCore.Data.FilterEnums;
using ThermoFisher.CommonCore.Data.Interfaces;
using ThermoFisher.CommonCore.RawFileReader;

namespace Raw2Csr;

internal sealed class DecodedScan
{
    public int RawScanNumber;
    public bool IsMs1;
    public float RtSec;
    public float IsoLo;
    public float IsoHi;
    public float IitMs;
    public float FaimsCv;
    public bool HasFaims;
    public float Tic;
    public float[] Mz = Array.Empty<float>();
    public float[] Int = Array.Empty<float>();
}

internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Contains("--dump-offsets"))
        {
            Console.WriteLine($"RtDiaShmHeader={Marshal.SizeOf<RtDiaShmHeader>()}");
            Console.WriteLine($"RtDiaTelemetryHeader={Marshal.SizeOf<RtDiaTelemetryHeader>()}");
            return 0;
        }

        string? inputPath = null;
        string? outputPath = null;
        string? udsNotifyPath = null;
        int threads = Math.Max(1, Environment.ProcessorCount);
        bool acceptedLicense = Environment.GetEnvironmentVariable("RTDIA_ACCEPT_THERMO_EULA") == "1";

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--input":
                case "-i":
                    inputPath = args[++i];
                    break;
                case "--output":
                case "-o":
                    outputPath = args[++i];
                    break;
                case "--threads":
                case "-t":
                    threads = int.Parse(args[++i], CultureInfo.InvariantCulture);
                    break;
                case "--uds-notify":
                    udsNotifyPath = args[++i];
                    break;
                case "--accept-thermo-license":
                    acceptedLicense = true;
                    break;
            }
        }

        if (!acceptedLicense)
        {
            Console.Error.WriteLine(
                "[ERROR] You must pass --accept-thermo-license (or set RTDIA_ACCEPT_THERMO_EULA=1) " +
                "to acknowledge Thermo Fisher Scientific's RawFileReader License Agreement.");
            return 2;
        }

        if (string.IsNullOrWhiteSpace(inputPath) || string.IsNullOrWhiteSpace(outputPath))
        {
            Console.Error.WriteLine(
                "Usage: raw2csr --input <Sample.raw> --output <Sample.csrbin> [--threads 16] " +
                "[--uds-notify /tmp/rtdia.sock] --accept-thermo-license");
            return 1;
        }

        if (!File.Exists(inputPath))
        {
            Console.Error.WriteLine($"[ERROR] Input file not found: {inputPath}");
            return 1;
        }

        var sw = Stopwatch.StartNew();
        string runStem = Path.GetFileNameWithoutExtension(inputPath);

        using var threadManager = RawFileReaderFactory.CreateThreadManager(inputPath);
        int firstScan, lastScan;
        float ms1MaxIit = 50.0f, ms2MaxIit = 3.0f;

        using (IRawDataPlus metaAccessor = threadManager.CreateThreadAccessor())
        {
            if (metaAccessor.IsError)
            {
                Console.Error.WriteLine($"[ERROR] Corrupt or unreadable RAW file: {metaAccessor.FileError.ErrorMessage}");
                return 3;
            }
            if (metaAccessor.InAcquisition)
            {
                Console.Error.WriteLine($"[ERROR] File is still InAcquisition (locked by Xcalibur): {inputPath}");
                return 4;
            }
            metaAccessor.SelectInstrument(Device.MS, 1);
            firstScan = metaAccessor.RunHeaderEx.FirstSpectrum;
            lastScan = metaAccessor.RunHeaderEx.LastSpectrum;
        }

        int totalScans = lastScan - firstScan + 1;
        var decoded = new DecodedScan[totalScans];

        // Pre-discover Trailer Extra field indices once for fast O(1) IIT & FAIMS extraction
        int iitTrailerIdx = -1;
        int maxIitTrailerIdx = -1;
        int faimsCvTrailerIdx = -1;
        using (IRawDataPlus headerAcc = threadManager.CreateThreadAccessor())
        {
            headerAcc.SelectInstrument(Device.MS, 1);
            var trailerFields = headerAcc.GetTrailerExtraHeaderInformation();
            for (int f = 0; f < trailerFields.Length; f++)
            {
                string lbl = trailerFields[f].Label ?? string.Empty;
                if (iitTrailerIdx < 0 && lbl.Contains("Ion Injection Time (ms)", StringComparison.OrdinalIgnoreCase))
                    iitTrailerIdx = f;
                else if (maxIitTrailerIdx < 0 && lbl.Contains("Max Inject Time", StringComparison.OrdinalIgnoreCase))
                    maxIitTrailerIdx = f;
                else if (faimsCvTrailerIdx < 0 && lbl.Contains("FAIMS CV", StringComparison.OrdinalIgnoreCase))
                    faimsCvTrailerIdx = f;
            }
        }

        // Multi-threaded scan decoding via thread-local CreateThreadAccessor()
        var parallelOpts = new ParallelOptions { MaxDegreeOfParallelism = threads };
        Parallel.ForEach(
            System.Collections.Concurrent.Partitioner.Create(0, totalScans),
            parallelOpts,
            range =>
            {
                using IRawDataPlus acc = threadManager.CreateThreadAccessor();
                acc.SelectInstrument(Device.MS, 1);

                for (int idx = range.Item1; idx < range.Item2; idx++)
                {
                    int scanNum = firstScan + idx;
                    var stats = acc.GetScanStatsForScanNumber(scanNum);
                    var filter = acc.GetFilterForScanNumber(scanNum);
                    bool isMs1 = filter.MSOrder == MSOrderType.Ms;

                    float isoLo = 0f, isoHi = 0f;
                    if (!isMs1 && filter.MSOrder == MSOrderType.Ms2)
                    {
                        double center = filter.GetMass(0);
                        double width = filter.GetIsolationWidth(0);
                        if (width <= 0) width = 2.0; // Fallback if method omits width in filter string
                        isoLo = (float)(center - 0.5 * width);
                        isoHi = (float)(center + 0.5 * width);
                    }

                    // Extract IIT & FAIMS CV from Trailer Extra without exception overhead
                    float iitMs = 0f, faimsCv = 0f;
                    bool hasFaims = filter.CompensationVoltage == TriState.On;
                    if (iitTrailerIdx >= 0)
                    {
                        object val = acc.GetTrailerExtraValue(scanNum, iitTrailerIdx);
                        if (val != null && float.TryParse(val.ToString(), NumberStyles.Float, CultureInfo.InvariantCulture, out float parsedIit))
                            iitMs = parsedIit;
                    }
                    if (hasFaims)
                    {
                        if (faimsCvTrailerIdx >= 0)
                        {
                            object val = acc.GetTrailerExtraValue(scanNum, faimsCvTrailerIdx);
                            if (val != null)
                                float.TryParse(val.ToString(), NumberStyles.Float, CultureInfo.InvariantCulture, out faimsCv);
                        }
                        else
                        {
                            faimsCv = (float)filter.CompensationVoltageValue(0);
                        }
                    }

                    // Hybrid FTMS (Orbitrap CentroidStream) -> ASTMS (Astral SegmentedScan) fallback
                    double[]? masses = null;
                    double[]? intensities = null;
                    if (stats.IsCentroidScan)
                    {
                        var cs = acc.GetCentroidStream(scanNum, false);
                        if (cs != null && cs.Masses != null && cs.Masses.Length > 0)
                        {
                            masses = cs.Masses;
                            intensities = cs.Intensities;
                        }
                    }
                    if (masses == null || masses.Length == 0)
                    {
                        var seg = acc.GetSegmentedScanFromScanNumber(scanNum, stats);
                        masses = seg.Positions;
                        intensities = seg.Intensities;
                    }

                    int rawPeaks = masses?.Length ?? 0;
                    // For MS2, drop low-specificity <195 m/z immonium ions & guard uint16 invariant (<=65535)
                    int startPeak = 0;
                    if (!isMs1 && rawPeaks > 0)
                    {
                        while (startPeak < rawPeaks && masses![startPeak] < 195.0) startPeak++;
                    }
                    int nPeaks = Math.Min(65535, Math.Max(0, rawPeaks - startPeak));

                    var mzArr = new float[nPeaks];
                    var intArr = new float[nPeaks];
                    bool needsSort = false;
                    for (int p = 0; p < nPeaks; p++)
                    {
                        mzArr[p] = (float)masses![startPeak + p];
                        intArr[p] = (float)intensities![startPeak + p];
                        if (p > 0 && mzArr[p] < mzArr[p - 1]) needsSort = true;
                    }
                    if (needsSort)
                    {
                        Array.Sort(mzArr, intArr);
                    }

                    decoded[idx] = new DecodedScan
                    {
                        RawScanNumber = scanNum,
                        IsMs1 = isMs1,
                        RtSec = (float)(stats.StartTime * 60.0),
                        IsoLo = isoLo,
                        IsoHi = isoHi,
                        IitMs = iitMs,
                        FaimsCv = faimsCv,
                        HasFaims = hasFaims,
                        Tic = (float)stats.TIC,
                        Mz = mzArr,
                        Int = intArr,
                    };
                }
            });

        double tDecode = sw.Elapsed.TotalSeconds;

        // Separate MS1 scans & dynamically discover unique MS2 isolation windows
        var ms1List = new List<DecodedScan>(totalScans / 50 + 16);
        var windowGroups = new Dictionary<(int LoMilli, int HiMilli), List<DecodedScan>>();
        bool anyFaims = false;
        float observedFaimsCv = 0f;

        foreach (var s in decoded)
        {
            if (s == null) continue;
            if (s.HasFaims)
            {
                anyFaims = true;
                observedFaimsCv = s.FaimsCv;
            }
            if (s.IsMs1)
            {
                ms1List.Add(s);
                if (s.IitMs > ms1MaxIit) ms1MaxIit = s.IitMs;
            }
            else if (s.IsoHi > s.IsoLo)
            {
                // Quantize window bounds to 0.001 Th to avoid float jitter while preserving *.43 mass-defect shifts
                var key = ((int)MathF.Round(s.IsoLo * 1000f), (int)MathF.Round(s.IsoHi * 1000f));
                if (!windowGroups.TryGetValue(key, out var list))
                {
                    list = new List<DecodedScan>(320);
                    windowGroups[key] = list;
                }
                list.Add(s);
                if (s.IitMs > ms2MaxIit) ms2MaxIit = s.IitMs;
            }
        }

        // Sort dynamic buckets ascending by window center
        var sortedKeys = windowGroups.Keys
            .OrderBy(k => 0.5 * (k.LoMilli + k.HiMilli))
            .ToArray();

        int nBuckets = sortedKeys.Length;
        var bucketBounds = new float[nBuckets * 2];
        var bucketScanOff = new int[nBuckets + 1];

        bool variableWin = false, overlapWin = false;
        float firstWidth = nBuckets > 0 ? (sortedKeys[0].HiMilli - sortedKeys[0].LoMilli) * 0.001f : 2.0f;

        int nMs2Scans = 0;
        long totalMs2PeaksLong = 0;
        for (int b = 0; b < nBuckets; b++)
        {
            float lo = sortedKeys[b].LoMilli * 0.001f;
            float hi = sortedKeys[b].HiMilli * 0.001f;
            bucketBounds[b * 2] = lo;
            bucketBounds[b * 2 + 1] = hi;

            if (MathF.Abs((hi - lo) - firstWidth) > 0.05f) variableWin = true;
            if (b > 0 && lo < bucketBounds[(b - 1) * 2 + 1] - 0.02f) overlapWin = true;

            var scansInBucket = windowGroups[sortedKeys[b]];
            bucketScanOff[b] = nMs2Scans;
            nMs2Scans += scansInBucket.Count;
            foreach (var sc in scansInBucket) totalMs2PeaksLong += sc.Mz.Length;
        }
        bucketScanOff[nBuckets] = nMs2Scans;

        if (totalMs2PeaksLong > int.MaxValue)
            throw new InvalidOperationException($"MS2 peak count {totalMs2PeaksLong} exceeds int32 CSR offset limit.");

        // Flatten MS1 CSR
        int nMs1Scans = ms1List.Count;
        var ms1Off = new int[nMs1Scans + 1];
        var ms1Rt = new float[nMs1Scans];
        var ms1Iit = new float[nMs1Scans];
        var ms1Tic = new float[nMs1Scans];
        int nMs1Peaks = 0;
        for (int i = 0; i < nMs1Scans; i++)
        {
            ms1Off[i] = nMs1Peaks;
            ms1Rt[i] = ms1List[i].RtSec;
            ms1Iit[i] = ms1List[i].IitMs;
            ms1Tic[i] = ms1List[i].Tic;
            nMs1Peaks += ms1List[i].Mz.Length;
        }
        ms1Off[nMs1Scans] = nMs1Peaks;

        var ms1Mz = new float[nMs1Peaks];
        var ms1Int = new float[nMs1Peaks];
        for (int i = 0; i < nMs1Scans; i++)
        {
            int dst = ms1Off[i];
            Array.Copy(ms1List[i].Mz, 0, ms1Mz, dst, ms1List[i].Mz.Length);
            Array.Copy(ms1List[i].Int, 0, ms1Int, dst, ms1List[i].Int.Length);
        }

        // Flatten MS2 CSR + 651-column uint16 2-Da coarse lookup index + nearest MS1 index map
        // Stage 1: Fast serial prefix sum of scan offsets (< 1 ms)
        int nMs2Peaks = (int)totalMs2PeaksLong;
        var ms2Off = new int[nMs2Scans + 1];
        var ms2Rt = new float[nMs2Scans];
        var ms2Mz = new float[nMs2Peaks];
        var ms2Int = new float[nMs2Peaks];
        var coarseBin = new ushort[nMs2Scans * ProtocolConstants.CoarseStride];
        var ms1Map = new int[nMs2Scans];

        var bucketLists = new List<DecodedScan>[nBuckets];
        int scanCursor = 0;
        int peakCursor = 0;
        for (int b = 0; b < nBuckets; b++)
        {
            var scansInBucket = windowGroups[sortedKeys[b]];
            bucketLists[b] = scansInBucket;
            for (int j = 0; j < scansInBucket.Count; j++)
            {
                var sc = scansInBucket[j];
                ms2Off[scanCursor] = peakCursor;
                ms2Rt[scanCursor] = sc.RtSec;
                peakCursor += sc.Mz.Length;
                scanCursor++;
            }
        }
        ms2Off[nMs2Scans] = peakCursor;

        // Stage 2: Lock-free multi-threaded copy + 651-col coarse-bin construction across 300 buckets
        Parallel.For(0, nBuckets, parallelOpts, b =>
        {
            var scansInBucket = bucketLists[b];
            int sBase = bucketScanOff[b];
            for (int j = 0; j < scansInBucket.Count; j++)
            {
                int sIdx = sBase + j;
                var sc = scansInBucket[j];
                int pDst = ms2Off[sIdx];
                int len = sc.Mz.Length;
                ms1Map[sIdx] = FindNearestMs1Index(ms1Rt, sc.RtSec);
                if (len > 0)
                {
                    Array.Copy(sc.Mz, 0, ms2Mz, pDst, len);
                    Array.Copy(sc.Int, 0, ms2Int, pDst, len);
                }
                BuildScanCoarseBins87(sc.Mz, coarseBin, sIdx * ProtocolConstants.CoarseStride);
            }
        });

        // Compute FAIMS-agnostic 0.0-0.8 min pre-gradient solvent baseline & PEG polymer score
        float preGradSum = 0f, gradSum = 0f;
        int preGradCnt = 0, gradCnt = 0, maxIitHits = 0;
        for (int i = 0; i < nMs1Scans; i++)
        {
            if (ms1Rt[i] <= 48.0f) { preGradSum += ms1Tic[i]; preGradCnt++; }
            else { gradSum += ms1Tic[i]; gradCnt++; }
            if (ms1MaxIit > 0 && ms1Iit[i] >= 0.95f * ms1MaxIit) maxIitHits++;
        }

        var telemetryHdr = new RtDiaTelemetryHeader
        {
            FaimsCvVolt = anyFaims ? observedFaimsCv : 0f,
            Ms1MaxIitMs = ms1MaxIit,
            Ms2MaxIitMs = ms2MaxIit,
            PreGradBgTicMean = preGradCnt > 0 ? preGradSum / preGradCnt : 0f,
            GradTicMean = gradCnt > 0 ? gradSum / gradCnt : 0f,
            PctMs1AtMaxIit = nMs1Scans > 0 ? (float)maxIitHits / nMs1Scans : 0f,
            LcPressureMaxBar = 0f,
            LcInjectDeltaBar = 0f,
            PegCombScore = EstimatePegCombScore(ms1Mz, ms1Int, ms1Off),
            NLcPoints = 0U,
        };

        uint flags = 0U;
        if (anyFaims) flags |= ProtocolConstants.FlagHasFaims;
        if (variableWin) flags |= ProtocolConstants.FlagVariableWindows;
        if (overlapWin) flags |= ProtocolConstants.FlagOverlappingWindows;

        double tPack = sw.Elapsed.TotalSeconds - tDecode;
        var swWrite = Stopwatch.StartNew();

        long writtenBytes = WriteCsrBinFile(
            outputPath,
            runStem,
            flags,
            nBuckets,
            bucketBounds,
            ms1Off,
            ms1Rt,
            ms1Mz,
            ms1Int,
            bucketScanOff,
            ms2Off,
            ms2Rt,
            ms2Mz,
            ms2Int,
            coarseBin,
            ms1Map,
            telemetryHdr,
            ms1Iit,
            ms1Tic);

        // Optional 16-byte Unix Domain Socket release-acquire barrier notification
        if (!string.IsNullOrWhiteSpace(udsNotifyPath))
        {
            SendUdsReadySignal(udsNotifyPath, ProtocolConstants.Fnv1a64(runStem), (ulong)writtenBytes);
        }

        double tWrite = swWrite.Elapsed.TotalSeconds;
        sw.Stop();
        Console.WriteLine(
            $"[raw2csr] Decoded {runStem}: MS1={nMs1Scans} scans ({nMs1Peaks:N0} peaks), " +
            $"MS2={nMs2Scans} scans across {nBuckets} buckets ({nMs2Peaks:N0} peaks), " +
            $"size={writtenBytes / (1024.0 * 1024.0):F1} MB in {sw.Elapsed.TotalSeconds:F2} s " +
            $"(decode={tDecode:F2}s, pack={tPack:F2}s, write={tWrite:F2}s)");
        return 0;
    }

    private static void BuildScanCoarseBins87(float[] sortedMz, ushort[] dst, int baseIdx)
    {
        int n = sortedMz.Length;
        int p = 0;
        for (int b = 0; b < (int)ProtocolConstants.NCoarseBins; b++)
        {
            float edge = ProtocolConstants.MzMinDa + b * ProtocolConstants.CoarseBinDa;
            while (p < n && sortedMz[p] < edge) p++;
            dst[baseIdx + b] = (ushort)p;
        }
        // Column 86 (87th entry): mandatory sentinel = total peaks in scan
        dst[baseIdx + (int)ProtocolConstants.NCoarseBins] = (ushort)n;
    }

    private static int FindNearestMs1Index(float[] ms1Rt, float targetRt)
    {
        if (ms1Rt.Length == 0) return 0;
        int idx = Array.BinarySearch(ms1Rt, targetRt);
        if (idx >= 0) return idx;
        int ins = ~idx;
        if (ins <= 0) return 0;
        if (ins >= ms1Rt.Length) return ms1Rt.Length - 1;
        return (targetRt - ms1Rt[ins - 1]) <= (ms1Rt[ins] - targetRt) ? ins - 1 : ins;
    }

    private static float EstimatePegCombScore(float[] ms1Mz, float[] ms1Int, int[] ms1Off)
    {
        // High-specificity 3-rung PEG (+1 ethoxylate ladder: +44.02621 & +88.05243 Da within ±6 ppm)
        // Prevents false triggers on dense 240k Orbitrap human proteome MS1 (~3,000 peaks/scan)
        int nScans = ms1Off.Length - 1;
        if (nScans == 0) return 0f;
        int step = Math.Max(1, nScans / 5);
        float maxPegFrac = 0f;
        for (int s = step / 2; s < nScans; s += step)
        {
            int p0 = ms1Off[s], p1 = ms1Off[s + 1];
            if (p1 - p0 < 10) continue;
            double totalInt = 0, pegInt = 0;
            for (int i = p0; i < p1; i++)
            {
                float mz = ms1Mz[i];
                totalInt += ms1Int[i];
                float tol1 = MathF.Max(0.0025f, mz * 6e-6f);
                float t1 = mz + 44.026215f;
                int h1 = Array.BinarySearch(ms1Mz, i + 1, p1 - (i + 1), t1);
                int c1 = h1 >= 0 ? h1 : ~h1;
                bool ok1 = (c1 < p1 && MathF.Abs(ms1Mz[c1] - t1) <= tol1) ||
                           (c1 > i + 1 && MathF.Abs(ms1Mz[c1 - 1] - t1) <= tol1);
                if (!ok1) continue;

                float t2 = mz + 88.052430f;
                int h2 = Array.BinarySearch(ms1Mz, i + 1, p1 - (i + 1), t2);
                int c2 = h2 >= 0 ? h2 : ~h2;
                bool ok2 = (c2 < p1 && MathF.Abs(ms1Mz[c2] - t2) <= tol1) ||
                           (c2 > i + 1 && MathF.Abs(ms1Mz[c2 - 1] - t2) <= tol1);
                if (ok2) pegInt += ms1Int[i];
            }
            if (totalInt > 0)
            {
                float frac = (float)(pegInt / totalInt);
                if (frac > maxPegFrac) maxPegFrac = frac;
            }
        }
        return maxPegFrac;
    }

    private static long WriteCsrBinFile(
        string outputPath,
        string runStem,
        uint flags,
        int nBuckets,
        float[] bucketBounds,
        int[] ms1Off,
        float[] ms1Rt,
        float[] ms1Mz,
        float[] ms1Int,
        int[] bucketScanOff,
        int[] ms2Off,
        float[] ms2Rt,
        float[] ms2Mz,
        float[] ms2Int,
        ushort[] coarseBin,
        int[] ms1Map,
        RtDiaTelemetryHeader telemetryHdr,
        float[] ms1Iit,
        float[] ms1Tic)
    {
        long cursor = 256;
        ulong NextBlock(long byteLen)
        {
            cursor = ProtocolConstants.Align64(cursor);
            ulong start = (ulong)cursor;
            cursor += byteLen;
            return start;
        }

        ulong offBucketBounds = NextBlock((long)bucketBounds.Length * sizeof(float));
        ulong offMs1Off = NextBlock((long)ms1Off.Length * sizeof(int));
        ulong offMs1Rt = NextBlock((long)ms1Rt.Length * sizeof(float));
        ulong offMs1Mz = NextBlock((long)ms1Mz.Length * sizeof(float));
        ulong offMs1Int = NextBlock((long)ms1Int.Length * sizeof(float));
        ulong offBucketScanOff = NextBlock((long)bucketScanOff.Length * sizeof(int));
        ulong offMs2Off = NextBlock((long)ms2Off.Length * sizeof(int));
        ulong offMs2Rt = NextBlock((long)ms2Rt.Length * sizeof(float));
        ulong offMs2Mz = NextBlock((long)ms2Mz.Length * sizeof(float));
        ulong offMs2Int = NextBlock((long)ms2Int.Length * sizeof(float));
        ulong offCoarseBin = NextBlock((long)coarseBin.Length * sizeof(ushort));
        ulong offMs1Map = NextBlock((long)ms1Map.Length * sizeof(int));
        ulong offTelemetry = NextBlock(64L + (long)ms1Iit.Length * sizeof(float) + (long)ms1Tic.Length * sizeof(float));
        long totalBytes = ProtocolConstants.Align64(cursor);

        var hdr = new RtDiaShmHeader
        {
            Magic = ProtocolConstants.MagicV21,
            Version = ProtocolConstants.VersionV21,
            Flags = flags,
            RunIdHash = ProtocolConstants.Fnv1a64(runStem),
            NBuckets = (uint)nBuckets,
            NMs1Scans = (uint)ms1Rt.Length,
            NMs2Scans = (uint)ms2Rt.Length,
            NMs1Peaks = (uint)ms1Mz.Length,
            NMs2Peaks = (uint)ms2Mz.Length,
            MzMinDa = ProtocolConstants.MzMinDa,
            CoarseBinDa = ProtocolConstants.CoarseBinDa,
            NCoarseBins = ProtocolConstants.NCoarseBins,
            TotalBytes = (ulong)totalBytes,
            OffBucketBounds = offBucketBounds,
            OffMs1Off = offMs1Off,
            OffMs1Rt = offMs1Rt,
            OffMs1Mz = offMs1Mz,
            OffMs1Int = offMs1Int,
            OffBucketScanOff = offBucketScanOff,
            OffMs2Off = offMs2Off,
            OffMs2Rt = offMs2Rt,
            OffMs2Mz = offMs2Mz,
            OffMs2Int = offMs2Int,
            OffCoarseBin = offCoarseBin,
            OffMs1Map = offMs1Map,
            OffTelemetry = offTelemetry,
        };

        string? dir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        using var fs = new FileStream(outputPath, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        WriteStruct(fs, ref hdr);
        WriteAlignedArray(fs, (long)offBucketBounds, bucketBounds);
        WriteAlignedArray(fs, (long)offMs1Off, ms1Off);
        WriteAlignedArray(fs, (long)offMs1Rt, ms1Rt);
        WriteAlignedArray(fs, (long)offMs1Mz, ms1Mz);
        WriteAlignedArray(fs, (long)offMs1Int, ms1Int);
        WriteAlignedArray(fs, (long)offBucketScanOff, bucketScanOff);
        WriteAlignedArray(fs, (long)offMs2Off, ms2Off);
        WriteAlignedArray(fs, (long)offMs2Rt, ms2Rt);
        WriteAlignedArray(fs, (long)offMs2Mz, ms2Mz);
        WriteAlignedArray(fs, (long)offMs2Int, ms2Int);
        WriteAlignedArray(fs, (long)offCoarseBin, coarseBin);
        WriteAlignedArray(fs, (long)offMs1Map, ms1Map);

        PadToOffset(fs, (long)offTelemetry);
        WriteStruct(fs, ref telemetryHdr);
        fs.Write(MemoryMarshal.AsBytes(ms1Iit.AsSpan()));
        fs.Write(MemoryMarshal.AsBytes(ms1Tic.AsSpan()));
        PadToOffset(fs, totalBytes);
        fs.Flush(true);
        return totalBytes;
    }

    private static void PadToOffset(FileStream fs, long targetOffset)
    {
        long pad = targetOffset - fs.Position;
        if (pad > 0)
        {
            Span<byte> zeros = stackalloc byte[(int)Math.Min(pad, 4096)];
            zeros.Clear();
            while (pad > 0)
            {
                int chunk = (int)Math.Min(pad, zeros.Length);
                fs.Write(zeros[..chunk]);
                pad -= chunk;
            }
        }
    }

    private static void WriteStruct<T>(FileStream fs, ref T value) where T : unmanaged
    {
        ReadOnlySpan<T> span = MemoryMarshal.CreateReadOnlySpan(ref value, 1);
        fs.Write(MemoryMarshal.AsBytes(span));
    }

    private static void WriteAlignedArray<T>(FileStream fs, long targetOffset, T[] data) where T : unmanaged
    {
        PadToOffset(fs, targetOffset);
        fs.Write(MemoryMarshal.AsBytes(data.AsSpan()));
    }

    private static void SendUdsReadySignal(string socketPath, ulong runHash, ulong totalBytes)
    {
        using var sock = new Socket(AddressFamily.Unix, SocketType.Dgram, ProtocolType.Unspecified);
        sock.Connect(new UnixDomainSocketEndPoint(socketPath));
        Span<byte> msg = stackalloc byte[16];
        MemoryMarshal.Write(msg[..8], in runHash);
        MemoryMarshal.Write(msg[8..16], in totalBytes);
        sock.Send(msg);
    }
}
