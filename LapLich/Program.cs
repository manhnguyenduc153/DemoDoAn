using Google.OrTools.Sat;
using System;
using System.Collections.Generic;
using System.Linq;

namespace LapLich
{
    public class Teacher
    {
        public int Id { get; set; }
        public string Name { get; set; }
        public string Subject { get; set; }
        public int QualityScore { get; set; }
        public int CostPerClass { get; set; }
        public List<string> AvailableSlots { get; set; } = new();
    }

    public class CourseClass
    {
        public int Id { get; set; }
        public string Name { get; set; }
        public string Subject { get; set; }
        public string Slot { get; set; }
    }

    class Program
    {
        static void Main(string[] args)
        {
            // =========================
            // SAMPLE DATA
            // =========================
            var teachers = new List<Teacher>
            {
                new Teacher
                {
                    Id = 1,
                    Name = "Teacher A",
                    Subject = "Math",
                    QualityScore = 95,
                    CostPerClass = 100,
                    AvailableSlots = new List<string> { "MON_AM", "TUE_AM" }
                },
                new Teacher
                {
                    Id = 2,
                    Name = "Teacher B",
                    Subject = "Math",
                    QualityScore = 80,
                    CostPerClass = 60,
                    AvailableSlots = new List<string> { "MON_AM", "MON_PM", "TUE_AM" }
                },
                new Teacher
                {
                    Id = 3,
                    Name = "Teacher C",
                    Subject = "Physics",
                    QualityScore = 88,
                    CostPerClass = 80,
                    AvailableSlots = new List<string> { "MON_PM", "WED_AM", "WED_PM" }
                },
                new Teacher
                {
                    Id = 4,
                    Name = "Teacher D",
                    Subject = "Physics",
                    QualityScore = 70,
                    CostPerClass = 50,
                    AvailableSlots = new List<string> { "MON_AM", "TUE_PM", "WED_AM" }
                },
                new Teacher
                {
                    Id = 5,
                    Name = "Teacher E",
                    Subject = "English",
                    QualityScore = 92,
                    CostPerClass = 90,
                    AvailableSlots = new List<string> { "TUE_AM", "TUE_PM", "THU_AM" }
                },
            };

            var classes = new List<CourseClass>
            {
                new CourseClass { Id = 1, Name = "Math-101",    Subject = "Math",    Slot = "MON_AM" },
                new CourseClass { Id = 2, Name = "Math-102",    Subject = "Math",    Slot = "TUE_AM" },
                new CourseClass { Id = 3, Name = "Physics-101", Subject = "Physics", Slot = "MON_PM" },
                new CourseClass { Id = 4, Name = "Physics-102", Subject = "Physics", Slot = "WED_AM" },
                new CourseClass { Id = 5, Name = "English-101", Subject = "English", Slot = "TUE_AM" },
            };

            // =========================
            // MODEL
            // =========================
            CpModel model = new CpModel();

            // Decision variables: x[(classId, teacherId)] = 1 nếu giáo viên đó dạy lớp đó => tạo các biến
            var x = new Dictionary<(int, int), BoolVar>();

            foreach (var c in classes)
            {
                foreach (var t in teachers)
                {
                    x[(c.Id, t.Id)] = model.NewBoolVar($"x_c{c.Id}_t{t.Id}");
                }
            }

            // =========================
            // CONSTRAINTS
            // =========================

            // 1. Mỗi lớp phải được giao đúng 1 giáo viên, => khởi tạo 1 biểu thức gồm tổ hợp các biến sẽ có tổng = 1 ở bước ràng buộc này, bên dưới là các ràng buộc
            foreach (var c in classes)
            {
                model.Add(
                    LinearExpr.Sum(teachers.Select(t => x[(c.Id, t.Id)])) == 1
                );
            }

            // 2. Giáo viên chỉ dạy đúng môn của mình
            foreach (var c in classes)
            {
                foreach (var t in teachers)
                {
                    if (t.Subject != c.Subject)
                        model.Add(x[(c.Id, t.Id)] == 0);
                }
            }

            // 3. Giáo viên chỉ dạy lớp trong slot mà họ rảnh
            foreach (var c in classes)
            {
                foreach (var t in teachers)
                {
                    if (!t.AvailableSlots.Contains(c.Slot))
                        model.Add(x[(c.Id, t.Id)] == 0);
                }
            }

            // 4. Mỗi giáo viên không dạy quá 1 lớp/slot (tránh trùng lịch)
            var allSlots = classes.Select(c => c.Slot).Distinct();
            foreach (var slot in allSlots)
            {
                var classesInSlot = classes.Where(c => c.Slot == slot).ToList();
                foreach (var t in teachers)
                {
                    if (classesInSlot.Count > 1)
                    {
                        model.Add(
                            LinearExpr.Sum(classesInSlot.Select(c => x[(c.Id, t.Id)])) <= 1
                        );
                    }
                }
            }

            // =========================
            // OBJECTIVE: Tối đa hóa điểm chất lượng - chi phí
            // =========================
            var objVars = (
                from c in classes
                from t in teachers
                select x[(c.Id, t.Id)]
            ).ToArray();
            // => đưa param về list objVars, sau đó objWeights sẽ lấy ra danh sách object với điểm NET
            var objWeights = (
                from c in classes
                from t in teachers
                select (long)((t.QualityScore * 10) - t.CostPerClass)
            ).ToArray();

            //Hàm này sẽ thêm biểu thức sum, để tìm ra giáo viên phù hợp, hàm này sẽ tổng hợp từ các bước trước, lấy ra được các tổ hợp có điểm NET lớn nhất
            model.Maximize(LinearExpr.WeightedSum(objVars, objWeights));

            // =========================
            // SOLVE
            // =========================
            CpSolver solver = new CpSolver();
            solver.StringParameters = "max_time_in_seconds:10.0";
            CpSolverStatus status = solver.Solve(model);

            // =========================
            // OUTPUT
            // =========================
            Console.WriteLine("===== KET QUA LAP LICH GIANG DAY =====\n");

            if (status == CpSolverStatus.Optimal || status == CpSolverStatus.Feasible)
            {
                string statusLabel = status == CpSolverStatus.Optimal ? "TOI UU" : "KHA THI";
                Console.WriteLine($"Trang thai: {statusLabel}\n");

                var sortedSlots = classes.Select(c => c.Slot).Distinct().OrderBy(s => s);

                foreach (var slot in sortedSlots)
                {
                    Console.WriteLine($"[{slot}]");
                    var slotClasses = classes.Where(c => c.Slot == slot);

                    foreach (var c in slotClasses)
                    {
                        foreach (var t in teachers)
                        {
                            if (solver.Value(x[(c.Id, t.Id)]) == 1)
                            {
                                int netScore = (t.QualityScore * 10) - t.CostPerClass;
                                Console.WriteLine($"   Lop       : {c.Name} ({c.Subject})");
                                Console.WriteLine($"   Giao vien : {t.Name}");
                                Console.WriteLine($"   Chat luong: {t.QualityScore}/100  |  Chi phi: {t.CostPerClass}  |  Diem net: {netScore}");
                                Console.WriteLine();
                            }
                        }
                    }
                }

                Console.WriteLine("======================================");
                Console.WriteLine($"Tong diem muc tieu: {solver.ObjectiveValue}");
                Console.WriteLine("======================================");
            }
            else
            {
                Console.WriteLine("Khong tim duoc lich phu hop.");
                Console.WriteLine("Kiem tra lai du lieu slot va giao vien.");
            }
        }
    }
}