using System.Globalization;
using System.Text;
using sii_lab4.Models;

namespace sii_lab4;

public partial class MainPage : ContentPage
{
    private const string ShowInit = "Начальные веса";
    private const string ShowWta = "«Победитель забирает всё»";
    private const string ShowFatigue = "С утомляемостью";

    private readonly double[][] _original = DataSet.Variant11;
    private readonly double[][] _normalized;

    private double[][]? _initWeights;   // общие начальные веса для обоих алгоритмов
    private int _seed;
    private TrainResult? _wta;
    private TrainResult? _fatigue;

    private readonly PlotDrawable _sourcePlot = new() { Title = "Исходные данные" };
    private readonly PlotDrawable _normPlot = new() { Title = "Нормированные данные и векторы весов", UnitCircle = true };
    private readonly PlotDrawable _scaledPlot = new() { Title = "Исходные данные и масштабированные веса" };

    public MainPage()
    {
        InitializeComponent();
        _normalized = _original.Select(KohonenNetwork.Normalize).ToArray();

        SourceView.Drawable = _sourcePlot;
        NormView.Drawable = _normPlot;
        ScaledView.Drawable = _scaledPlot;

        _sourcePlot.Points = _original;
        _normPlot.Points = _normalized;
        _scaledPlot.Points = _original;

        ResultLabel.Text = DataTable();
    }

    // ---------- Кнопки ----------

    // Пункт 1: случайные нормированные веса
    private void OnRandomClicked(object sender, EventArgs e)
    {
        if (!TryReadNeurons(out int n)) return;
        MakeWeights(n);
        Refresh(ShowInit);
    }

    // Пункт 2: классический алгоритм
    private void OnTrainWtaClicked(object sender, EventArgs e) => Train(fatigue: false);

    // Пункт 3: с утомляемостью нейронов
    private void OnTrainFatigueClicked(object sender, EventArgs e) => Train(fatigue: true);

    // Сравнение двух алгоритмов на 100 разных начальных весах
    private void OnCompareClicked(object sender, EventArgs e)
    {
        if (!TryReadNeurons(out int n) || !TryReadSettings(out var s)) return;

        const int runs = 100;
        var sb = new StringBuilder();
        sb.AppendLine($"Среднее по {runs} запускам (у обоих алгоритмов одинаковые начальные веса в каждом запуске):");
        sb.AppendLine($"{"",-28}{"циклов",10}{"стабил.",10}{"мс",10}{"ошибка",10}{"«мёртвых»",11}");
        foreach (bool fat in new[] { false, true })
        {
            double epochs = 0, stable = 0, ms = 0, qe = 0, dead = 0;
            for (int seed = 1; seed <= runs; seed++)
            {
                var w0 = KohonenNetwork.RandomWeights(n, 2, new Random(seed));
                s.Fatigue = fat;
                s.Seed = seed;
                var r = KohonenNetwork.Train(_normalized, w0, s, writeLog: false);
                epochs += r.Epochs; stable += r.StableEpoch; ms += r.Milliseconds; qe += r.QuantError;
                dead += n - r.Winners.Distinct().Count();
            }
            string name = fat ? "С утомляемостью" : "Победитель забирает всё";
            sb.AppendLine($"{name,-28}{epochs / runs,10:0.0}{stable / runs,10:0.0}{ms / runs,10:0.000}{qe / runs,10:0.0000}{dead / runs,11:0.00}");
        }
        sb.AppendLine("циклов — до останова по ε; стабил. — цикл, после которого разбиение на кластеры не менялось;");
        sb.AppendLine("ошибка — среднее расстояние от объекта до вектора его нейрона; «мёртвых» — нейронов без объектов.");
        CompareLabel.Text = sb.ToString();
    }

    private void OnShowChanged(object sender, EventArgs e)
    {
        if (ShowPicker.SelectedItem is string what) Show(what);
    }

    // ---------- Логика ----------

    private void MakeWeights(int n)
    {
        // Зерно генератора: если задано, результат можно повторить; иначе случайное
        _seed = int.TryParse(SeedEntry.Text, out int seed) && seed > 0 ? seed : Random.Shared.Next(1, 1_000_000);
        _initWeights = KohonenNetwork.RandomWeights(n, 2, new Random(_seed));
        _wta = null;
        _fatigue = null;
        CompareLabel.Text = "";
        LogLabel.Text = "";
    }

    private void Train(bool fatigue)
    {
        if (!TryReadNeurons(out int n) || !TryReadSettings(out var s)) return;

        // Если весов ещё нет или изменилось число нейронов — генерируем новые
        if (_initWeights == null || _initWeights.Length != n) MakeWeights(n);

        s.Fatigue = fatigue;
        s.Seed = _seed;
        var r = KohonenNetwork.Train(_normalized, _initWeights!, s);
        if (fatigue) _fatigue = r; else _wta = r;

        LogLabel.Text = (fatigue ? ShowFatigue : ShowWta) + "\n" + string.Join("\n", r.Log);
        CompareLabel.Text = PairComparison();
        Refresh(fatigue ? ShowFatigue : ShowWta);
    }

    // Обновить список в Picker и показать выбранное
    private void Refresh(string select)
    {
        var items = new List<string> { ShowInit };
        if (_wta != null) items.Add(ShowWta);
        if (_fatigue != null) items.Add(ShowFatigue);
        ShowPicker.ItemsSource = items;
        ShowPicker.SelectedItem = select;   // вызовет OnShowChanged
        Show(select);
    }

    private void Show(string what)
    {
        if (_initWeights == null) return;
        var r = what == ShowWta ? _wta : what == ShowFatigue ? _fatigue : null;

        _sourcePlot.Clusters = _normPlot.Clusters = _scaledPlot.Clusters = r?.Winners;
        _normPlot.Vectors.Clear();
        _scaledPlot.Vectors.Clear();
        _scaledPlot.Crosses.Clear();

        for (int j = 0; j < _initWeights.Length; j++)
        {
            var c = PlotDrawable.ClusterColor(j);
            var w0 = _initWeights[j];
            _normPlot.Vectors.Add(new PlotVector(w0[0], w0[1], r == null ? c : c.WithAlpha(0.5f),
                r == null ? $"N{j + 1}" : "", Dashed: r != null));
        }

        if (r != null)
        {
            var scaled = KohonenNetwork.Scale(r.Weights, _original, r.Winners);
            for (int j = 0; j < r.Weights.Length; j++)
            {
                var c = PlotDrawable.ClusterColor(j);
                _normPlot.Vectors.Add(new PlotVector(r.Weights[j][0], r.Weights[j][1], c, $"N{j + 1}"));
                if (scaled[j] is { } sv) _scaledPlot.Vectors.Add(new PlotVector(sv[0], sv[1], c, $"N{j + 1}"));
                if (KohonenNetwork.Centroid(_original, r.Winners, j) is { } cen) _scaledPlot.Crosses.Add((cen[0], cen[1], c));
            }
        }

        ResultLabel.Text = r == null ? DataTable() : ResultText(r, what);
        SourceView.Invalidate();
        NormView.Invalidate();
        ScaledView.Invalidate();
    }

    // ---------- Текст ----------

    private string DataTable()
    {
        var sb = new StringBuilder();
        sb.AppendLine("  №      x1      x2   |   x1 норм.  x2 норм.");
        for (int i = 0; i < _original.Length; i++)
            sb.AppendLine($"{i + 1,3}{_original[i][0],8}{_original[i][1],8}   |{_normalized[i][0],10:0.0000}{_normalized[i][1],10:0.0000}");

        if (_initWeights != null)
        {
            sb.AppendLine();
            sb.AppendLine($"Начальные веса (случайные, нормированные), зерно {_seed}:");
            for (int j = 0; j < _initWeights.Length; j++)
                sb.AppendLine($"  N{j + 1}: ({_initWeights[j][0]:0.0000}; {_initWeights[j][1]:0.0000})");
        }
        return sb.ToString();
    }

    private string ResultText(TrainResult r, string name)
    {
        var scaled = KohonenNetwork.Scale(r.Weights, _original, r.Winners);
        var sb = new StringBuilder();
        sb.AppendLine($"{name} (зерно {_seed}): циклов до останова {r.Epochs}{(r.Converged ? "" : " (достигнут лимит)")}, " +
                      $"разбиение стабильно с цикла {r.StableEpoch}, время {r.Milliseconds:0.000} мс, " +
                      $"ошибка квантования {r.QuantError:0.0000}");
        sb.AppendLine();
        for (int j = 0; j < r.Weights.Length; j++)
        {
            var w = r.Weights[j];
            var members = Enumerable.Range(0, _original.Length).Where(i => r.Winners[i] == j)
                .Select(i => $"{i + 1}({_original[i][0]};{_original[i][1]})");
            var cen = KohonenNetwork.Centroid(_original, r.Winners, j);
            sb.AppendLine($"N{j + 1}: веса ({w[0]:0.0000}; {w[1]:0.0000})");
            sb.AppendLine(scaled[j] is { } sv
                ? $"    масштаб. ({sv[0]:0.00}; {sv[1]:0.00}), центр кластера ({cen![0]:0.00}; {cen[1]:0.00})"
                : "    не победил ни разу («мёртвый» нейрон)");
            sb.AppendLine($"    объекты: {string.Join(", ", members)}");
        }
        return sb.ToString();
    }

    // Сравнение двух алгоритмов на одних и тех же начальных весах
    private string PairComparison()
    {
        if (_wta == null || _fatigue == null)
            return "Обучите сеть обоими алгоритмами (кнопки 2 и 3), чтобы сравнить их на одних начальных весах.";

        int n = _initWeights!.Length;
        var sb = new StringBuilder();
        sb.AppendLine($"{"",-28}{"циклов",10}{"стабил.",10}{"мс",10}{"ошибка",10}{"«мёртвых»",11}");
        foreach (var (name, r) in new[] { ("Победитель забирает всё", _wta), ("С утомляемостью", _fatigue) })
            sb.AppendLine($"{name,-28}{r.Epochs,10}{r.StableEpoch,10}{r.Milliseconds,10:0.000}{r.QuantError,10:0.0000}{n - r.Winners.Distinct().Count(),11}");
        return sb.ToString();
    }

    // ---------- Ввод ----------

    private bool TryReadNeurons(out int n)
    {
        ErrorLabel.IsVisible = false;
        if (int.TryParse(NeuronsEntry.Text, out n) && n >= 1 && n <= 8) return true;
        return Fail("Число нейронов должно быть целым от 1 до 8.");
    }

    private bool TryReadSettings(out TrainSettings s)
    {
        s = new TrainSettings();
        if (!TryParse(EtaEntry.Text, out double eta) || eta < 0.3 || eta > 0.7)
            return Fail("Константа обучения на 1 цикле должна быть от 0.3 до 0.7.");
        if (!TryParse(DecayEntry.Text, out double decay) || decay <= 0 || decay >= 1)
            return Fail("Множитель η должен быть больше 0 и меньше 1.");
        if (!TryParse(EpsEntry.Text, out double eps) || eps <= 0)
            return Fail("ε должно быть положительным числом.");
        if (!TryParse(PMinEntry.Text, out double pmin) || pmin <= 0 || pmin > 1)
            return Fail("p_min должно быть больше 0 и не больше 1.");

        s.Eta0 = eta;
        s.Decay = decay;
        s.Epsilon = eps;
        s.PMin = pmin;
        return true;
    }

    private static bool TryParse(string? text, out double value) =>
        double.TryParse((text ?? "").Replace(',', '.'), NumberStyles.Float, CultureInfo.InvariantCulture, out value);

    private bool Fail(string message)
    {
        ErrorLabel.Text = message;
        ErrorLabel.IsVisible = true;
        return false;
    }
}
