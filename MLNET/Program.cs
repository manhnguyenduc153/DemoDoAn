using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Linq;

Console.OutputEncoding = System.Text.Encoding.UTF8;

var mlContext = new MLContext(seed: 42);

// ============================================================
//  TRAINING DATA
// ============================================================

var trainingData = new List<TeacherClassData>
{
    // ===== GOOD CASE =====
    new() {
        TeacherQuality=95, TeacherCost=100, CertificateLevel=3,
        ClassDifficulty=3, SlotValue=1,
        SubjectMatch=1, AvailabilityMatch=1,
        SuitabilityScore=9.5f
    },

    new() {
        TeacherQuality=85, TeacherCost=70, CertificateLevel=2,
        ClassDifficulty=2, SlotValue=1,
        SubjectMatch=1, AvailabilityMatch=1,
        SuitabilityScore=8.5f
    },

    // ===== A GOOD BUT COST BAD =====
    new() {
        TeacherQuality=95, TeacherCost=200, CertificateLevel=3,
        ClassDifficulty=3, SlotValue=1,
        SubjectMatch=1, AvailabilityMatch=1,
        SuitabilityScore=6.5f
    },

    // ===== A GOOD BUT NOT AVAILABLE (UNHAPPY CASE) =====
    new() {
        TeacherQuality=95, TeacherCost=80, CertificateLevel=3,
        ClassDifficulty=3, SlotValue=3,
        SubjectMatch=1, AvailabilityMatch=0,
        SuitabilityScore=2.0f
    },

    // ===== SUBJECT MISMATCH =====
    new() {
        TeacherQuality=90, TeacherCost=60, CertificateLevel=3,
        ClassDifficulty=3, SlotValue=1,
        SubjectMatch=0, AvailabilityMatch=1,
        SuitabilityScore=3.0f
    },

    // ===== LOW QUALITY BUT CHEAP =====
    new() {
        TeacherQuality=60, TeacherCost=20, CertificateLevel=1,
        ClassDifficulty=3, SlotValue=1,
        SubjectMatch=1, AvailabilityMatch=1,
        SuitabilityScore=5.5f
    }
};

// ============================================================
//  LOAD DATA
// ============================================================

var dataView = mlContext.Data.LoadFromEnumerable(trainingData);

// ============================================================
//  PIPELINE
// ============================================================

var pipeline = mlContext.Transforms
    .Concatenate("Features",
        nameof(TeacherClassData.TeacherQuality),
        nameof(TeacherClassData.TeacherCost),
        nameof(TeacherClassData.CertificateLevel),
        nameof(TeacherClassData.ClassDifficulty),
        nameof(TeacherClassData.SlotValue),
        nameof(TeacherClassData.SubjectMatch),
        nameof(TeacherClassData.AvailabilityMatch))
    .Append(mlContext.Regression.Trainers.FastTree(
        labelColumnName: nameof(TeacherClassData.SuitabilityScore)));

// ============================================================
//  TRAIN
// ============================================================

Console.WriteLine("⏳ Training model...");
var model = pipeline.Fit(dataView);
Console.WriteLine("✅ Training completed!\n");

// ============================================================
//  PREDICTOR
// ============================================================

var predictor = mlContext.Model.CreatePredictionEngine<
    TeacherClassData, TeacherClassPrediction>(model);

// ============================================================
//  TEST CASES (with UNHAPPY CASES)
// ============================================================

var testCases = new[]
{
    ("CASE 1 - Ideal match",
        new TeacherClassData
        {
            TeacherQuality = 95,
            TeacherCost = 80,
            CertificateLevel = 3,
            ClassDifficulty = 3,
            SlotValue = 1,
            SubjectMatch = 1,
            AvailabilityMatch = 1
        }),

    ("CASE 2 - High quality BUT expensive (unhappy trade-off)",
        new TeacherClassData
        {
            TeacherQuality = 95,
            TeacherCost = 220,
            CertificateLevel = 3,
            ClassDifficulty = 3,
            SlotValue = 1,
            SubjectMatch = 1,
            AvailabilityMatch = 1
        }),

    ("CASE 3 - Good teacher BUT not available (critical failure)",
        new TeacherClassData
        {
            TeacherQuality = 90,
            TeacherCost = 60,
            CertificateLevel = 3,
            ClassDifficulty = 3,
            SlotValue = 3,
            SubjectMatch = 1,
            AvailabilityMatch = 0
        }),

    ("CASE 4 - Wrong subject (hard mismatch)",
        new TeacherClassData
        {
            TeacherQuality = 92,
            TeacherCost = 70,
            CertificateLevel = 3,
            ClassDifficulty = 2,
            SlotValue = 1,
            SubjectMatch = 0,
            AvailabilityMatch = 1
        }),

    ("CASE 5 - Low quality BUT cheap (acceptable fallback)",
        new TeacherClassData
        {
            TeacherQuality = 60,
            TeacherCost = 20,
            CertificateLevel = 1,
            ClassDifficulty = 2,
            SlotValue = 1,
            SubjectMatch = 1,
            AvailabilityMatch = 1
        })
};

// ============================================================
//  PRINT INPUT + PREDICT
// ============================================================

Console.WriteLine("🎯 TEACHER - CLASS SUITABILITY (FULL INPUT LOG)");
Console.WriteLine(new string('─', 100));

foreach (var (name, input) in testCases)
{
    var prediction = predictor.Predict(input);

    // =========================
    // INPUT FULL LOG
    // =========================
    Console.WriteLine($"\n📌 CASE: {name}");
    Console.WriteLine("──────────────── INPUT FEATURES ────────────────");

    Console.WriteLine($"TeacherQuality    : {input.TeacherQuality}");
    Console.WriteLine($"TeacherCost       : {input.TeacherCost}");
    Console.WriteLine($"CertificateLevel  : {input.CertificateLevel}");
    Console.WriteLine($"ClassDifficulty   : {input.ClassDifficulty}");
    Console.WriteLine($"SlotValue         : {input.SlotValue}");
    Console.WriteLine($"SubjectMatch      : {input.SubjectMatch}");
    Console.WriteLine($"AvailabilityMatch : {input.AvailabilityMatch}");

    // =========================
    // DERIVED INSIGHT (optional debug)
    // =========================
    Console.WriteLine("\n──────────────── DERIVED INFO ────────────────");

    Console.WriteLine($"High Quality?     : {(input.TeacherQuality >= 85 ? "YES" : "NO")}");
    Console.WriteLine($"Expensive?        : {(input.TeacherCost >= 100 ? "YES" : "NO")}");
    Console.WriteLine($"Available?        : {(input.AvailabilityMatch == 1 ? "YES" : "NO")}");
    Console.WriteLine($"Subject Match?    : {(input.SubjectMatch == 1 ? "YES" : "NO")}");

    // =========================
    // OUTPUT
    // =========================
    Console.WriteLine("\n──────────────── OUTPUT ────────────────");

    Console.WriteLine($"Suitability Score : {prediction.Score:F2}");

    string label =
        prediction.Score >= 8 ? "🟢 EXCELLENT MATCH"
      : prediction.Score >= 6 ? "🟡 GOOD MATCH"
      : prediction.Score >= 4 ? "🟠 WEAK MATCH"
      : "🔴 BAD MATCH";

    Console.WriteLine($"Evaluation        : {label}");

    Console.WriteLine(new string('─', 100));
}

// ============================================================
//  MODELS
// ============================================================

public class TeacherClassData
{
    public float TeacherQuality { get; set; }
    public float TeacherCost { get; set; }
    public float CertificateLevel { get; set; }

    public float ClassDifficulty { get; set; }
    public float SlotValue { get; set; }

    public float SubjectMatch { get; set; }
    public float AvailabilityMatch { get; set; }

    public float SuitabilityScore { get; set; }
}

public class TeacherClassPrediction
{
    [ColumnName("Score")]
    public float Score { get; set; }
}