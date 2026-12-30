// Copyright (c) 2026 Xiaomeng Xu
// Licensed under the MIT + NO CLAUDE License (MITNC-1.0). See LICENSE for details.

using System.Runtime.InteropServices;
using System.Text;

namespace Raw2Csr;

public static class ProtocolConstants
{
    public const ulong MagicV21 = 0x5254444941563231UL; // "RTDIAV21"
    public const uint VersionV21 = 21U;
    public const int Alignment = 64;
    public const uint MzMinDa = 200U;
    public const uint CoarseBinDa = 2U;
    public const uint NCoarseBins = 650U;
    public const int CoarseStride = 651; // 650 x 2-Da bins + 1 sentinel column (optimal for ~3,000-peak Astral MS2)

    public const uint FlagHasFaims = 1U << 0;
    public const uint FlagVariableWindows = 1U << 1;
    public const uint FlagOverlappingWindows = 1U << 2;

    public static long Align64(long offset)
    {
        long rem = offset % Alignment;
        return rem == 0 ? offset : offset + (Alignment - rem);
    }

    public static ulong Fnv1a64(string text)
    {
        ulong h = 0xCBF29CE484222325UL;
        foreach (byte b in Encoding.UTF8.GetBytes(text))
        {
            h ^= b;
            h *= 0x100000001B3UL;
        }
        return h;
    }
}

/// <summary>
/// Byte-exact 256-byte C/Python-aligned header (`protocol/shm_header_v21.h`).
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 256)]
public unsafe struct RtDiaShmHeader
{
    [FieldOffset(0)]   public ulong Magic;
    [FieldOffset(8)]   public uint Version;
    [FieldOffset(12)]  public uint Flags;
    [FieldOffset(16)]  public ulong RunIdHash;
    [FieldOffset(24)]  public uint NBuckets;
    [FieldOffset(28)]  public uint NMs1Scans;
    [FieldOffset(32)]  public uint NMs2Scans;
    [FieldOffset(36)]  public uint NMs1Peaks;
    [FieldOffset(40)]  public uint NMs2Peaks;
    [FieldOffset(44)]  public uint MzMinDa;
    [FieldOffset(48)]  public uint CoarseBinDa;
    [FieldOffset(52)]  public uint NCoarseBins;
    [FieldOffset(56)]  public ulong TotalBytes;

    [FieldOffset(64)]  public ulong OffBucketBounds;
    [FieldOffset(72)]  public ulong OffMs1Off;
    [FieldOffset(80)]  public ulong OffMs1Rt;
    [FieldOffset(88)]  public ulong OffMs1Mz;
    [FieldOffset(96)]  public ulong OffMs1Int;
    [FieldOffset(104)] public ulong OffBucketScanOff;
    [FieldOffset(112)] public ulong OffMs2Off;
    [FieldOffset(120)] public ulong OffMs2Rt;
    [FieldOffset(128)] public ulong OffMs2Mz;
    [FieldOffset(136)] public ulong OffMs2Int;
    [FieldOffset(144)] public ulong OffCoarseBin;
    [FieldOffset(152)] public ulong OffMs1Map;
    [FieldOffset(160)] public ulong OffTelemetry;

    [FieldOffset(168)] public fixed byte Reserved[88];
}

/// <summary>
/// Byte-exact 64-byte hardware telemetry header stored at `OffTelemetry`.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 64)]
public unsafe struct RtDiaTelemetryHeader
{
    [FieldOffset(0)]  public float FaimsCvVolt;
    [FieldOffset(4)]  public float Ms1MaxIitMs;
    [FieldOffset(8)]  public float Ms2MaxIitMs;
    [FieldOffset(12)] public float PreGradBgTicMean;
    [FieldOffset(16)] public float GradTicMean;
    [FieldOffset(20)] public float PctMs1AtMaxIit;
    [FieldOffset(24)] public float LcPressureMaxBar;
    [FieldOffset(28)] public float LcInjectDeltaBar;
    [FieldOffset(32)] public float PegCombScore;
    [FieldOffset(36)] public uint NLcPoints;
    [FieldOffset(40)] public fixed byte Reserved[24];
}
