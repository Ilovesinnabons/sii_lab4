using System.Diagnostics;

namespace sii_lab4.Models;

// Параметры обучения
public class TrainSettings
{
    public double Eta0 { get; set; } = 0.5;        // константа обучения на 1 цикле (0.3..0.7)
    public double Decay { get; set; } = 0.9;       // множитель q: после каждого цикла η := η·q
    public double Epsilon { get; set; } = 0.001;   // останов: веса за цикл изменились меньше, чем на ε
    public int MaxEpochs { get; set; } = 1000;     // ограничение на число циклов
    public bool Fatigue { get; set; }              // использовать утомляемость нейронов
    public double PMin { get; set; } = 0.5;        // порог потенциала для участия в конкуренции
    public int Seed { get; set; } = 1;             // зерно для перемешивания объектов в каждом цикле
}

// Результат обучения
public class TrainResult
{
    public int Epochs { get; set; }                // число циклов (эпох) до останова
    public int StableEpoch { get; set; }           // цикл, после которого разбиение на кластеры больше не менялось
    public bool Converged { get; set; }            // остановились по ε, а не по лимиту циклов
    public double Milliseconds { get; set; }       // время обучения
    public double[][] Weights { get; set; } = Array.Empty<double[]>();
    public int[] Winners { get; set; } = Array.Empty<int>();   // номер нейрона-победителя для каждого объекта
    public double QuantError { get; set; }         // среднее расстояние от объекта до его нейрона
    public List<string> Log { get; } = new();
}

// Самоорганизующаяся карта Кохонена, обучение «Победитель забирает всё» (WTA)
public static class KohonenNetwork
{
    // Нормировка вектора на единичную длину
    public static double[] Normalize(double[] v)
    {
        double len = Math.Sqrt(v.Sum(c => c * c));
        return len == 0 ? (double[])v.Clone() : v.Select(c => c / len).ToArray();
    }

    // Пункт 1: случайные веса каждого выходного нейрона, затем нормировка
    public static double[][] RandomWeights(int neurons, int dim, Random rnd)
    {
        var w = new double[neurons][];
        for (int j = 0; j < neurons; j++)
        {
            double[] v;
            do v = Enumerable.Range(0, dim).Select(_ => rnd.NextDouble() * 2 - 1).ToArray();
            while (v.All(c => c == 0));
            w[j] = Normalize(v);
        }
        return w;
    }

    public static double Distance(double[] a, double[] b) =>
        Math.Sqrt(a.Zip(b, (x, y) => (x - y) * (x - y)).Sum());

    // Номер ближайшего нейрона (для нормированных векторов это то же, что максимум скалярного произведения)
    public static int Winner(double[][] w, double[] x, bool[]? allowed = null)
    {
        int best = -1;
        double bestD = double.MaxValue;
        for (int j = 0; j < w.Length; j++)
        {
            if (allowed != null && !allowed[j]) continue;
            double d = Distance(w[j], x);
            if (d < bestD) { bestD = d; best = j; }
        }
        return best;
    }

    // Пункты 2 и 3: обучение. x — нормированные объекты, initWeights — начальные нормированные веса
    public static TrainResult Train(double[][] x, double[][] initWeights, TrainSettings s, bool writeLog = true)
    {
        var result = new TrainResult();
        int n = initWeights.Length;
        var w = initWeights.Select(v => (double[])v.Clone()).ToArray();

        // Потенциалы нейронов для механизма утомляемости: сначала все нейроны «бодрые»
        var p = Enumerable.Repeat(1.0, n).ToArray();
        var allowed = new bool[n];

        double eta = s.Eta0;
        var order = Enumerable.Range(0, x.Length).ToArray();
        var rnd = new Random(s.Seed);
        int[]? lastPartition = null;
        var sw = Stopwatch.StartNew();

        for (int epoch = 1; epoch <= s.MaxEpochs; epoch++)
        {
            double maxChange = 0;
            var wins = new int[n];

            // Объекты подаются в случайном порядке, чтобы порядок в таблице не влиял на результат
            rnd.Shuffle(order);

            foreach (int idx in order)
            {
                var xi = x[idx];
                int j;
                if (s.Fatigue)
                {
                    // В конкуренции участвуют только нейроны с потенциалом не ниже p_min
                    for (int k = 0; k < n; k++) allowed[k] = p[k] >= s.PMin;
                    j = Winner(w, xi, allowed);
                    if (j < 0) j = Winner(w, xi);   // на случай, если все устали

                    // Победитель устаёт, остальные восстанавливаются
                    for (int k = 0; k < n; k++)
                        p[k] = k == j ? p[k] - s.PMin : Math.Min(1.0, p[k] + 1.0 / n);
                }
                else
                {
                    j = Winner(w, xi);
                }

                // Правило Кохонена: веса победителя сдвигаются к объекту, затем нормируются
                var old = w[j];
                var moved = old.Zip(xi, (wc, xc) => wc + eta * (xc - wc)).ToArray();
                w[j] = Normalize(moved);
                maxChange = Math.Max(maxChange, Distance(old, w[j]));
                wins[j]++;
            }

            if (writeLog)
                result.Log.Add($"Цикл {epoch}: η = {eta:0.0000}, макс. изменение весов = {maxChange:0.00000}, " +
                               $"победы нейронов: {string.Join(" / ", wins)}");

            // Запоминаем, когда разбиение объектов по нейронам перестало меняться
            var partition = x.Select(v => Winner(w, v)).ToArray();
            if (lastPartition == null || !partition.SequenceEqual(lastPartition)) result.StableEpoch = epoch;
            lastPartition = partition;

            result.Epochs = epoch;
            if (maxChange < s.Epsilon) { result.Converged = true; break; }
            eta *= s.Decay;   // уменьшаем константу обучения от цикла к циклу
        }

        sw.Stop();
        result.Milliseconds = sw.Elapsed.TotalMilliseconds;
        result.Weights = w;

        // Итоговое разбиение: каждый объект относится к ближайшему нейрону (без утомляемости)
        result.Winners = x.Select(xi => Winner(w, xi)).ToArray();
        result.QuantError = x.Select((xi, i) => Distance(xi, w[result.Winners[i]])).Average();
        return result;
    }

    // Пункт 5: масштабирование вектора весов. Направление нейрона сохраняется, длина равна
    // средней проекции исходных объектов его кластера на это направление:
    //   k_j = (1/|C_j|) * Σ (x_i · w_j),   w_j' = k_j * w_j.
    // Конец вектора — ближайшая к центру кластера точка на луче нейрона.
    // Если нейрон не выиграл ни одного объекта, возвращается null.
    public static double[]?[] Scale(double[][] weights, double[][] original, int[] winners)
    {
        var res = new double[]?[weights.Length];
        for (int j = 0; j < weights.Length; j++)
        {
            var members = original.Where((_, i) => winners[i] == j).ToList();
            if (members.Count == 0) { res[j] = null; continue; }
            double k = members.Average(xi => xi.Zip(weights[j], (a, b) => a * b).Sum());
            res[j] = weights[j].Select(c => c * k).ToArray();
        }
        return res;
    }

    // Центр (среднее) исходных объектов кластера — для сравнения с масштабированным вектором
    public static double[]? Centroid(double[][] original, int[] winners, int j)
    {
        var members = original.Where((_, i) => winners[i] == j).ToList();
        if (members.Count == 0) return null;
        return Enumerable.Range(0, original[0].Length).Select(c => members.Average(m => m[c])).ToArray();
    }
}
