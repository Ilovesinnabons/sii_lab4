using HAlign = Microsoft.Maui.Graphics.HorizontalAlignment;
using VAlign = Microsoft.Maui.Graphics.VerticalAlignment;

namespace sii_lab4.Models;

// Вектор, который рисуется из начала координат
public record PlotVector(double X, double Y, Color Color, string Label, bool Dashed = false);

// Рисование точек и векторов на плоскости для стандартного GraphicsView
public class PlotDrawable : IDrawable
{
    public static readonly Color[] Palette =
    {
        Color.FromArgb("#2a78d6"), Color.FromArgb("#e8743b"), Color.FromArgb("#1a9e5f"),
        Color.FromArgb("#8b5cc7"), Color.FromArgb("#d6345b"), Color.FromArgb("#0f9aa8"),
        Color.FromArgb("#b38a00"), Color.FromArgb("#6b6b6b"),
    };

    public static Color ClusterColor(int k) => k < 0 ? Colors.Gray : Palette[k % Palette.Length];

    public string Title { get; set; } = "";
    public double[][] Points { get; set; } = Array.Empty<double[]>();
    public int[]? Clusters { get; set; }            // номер нейрона для каждой точки (цвет)
    public List<PlotVector> Vectors { get; } = new();
    public List<(double X, double Y, Color Color)> Crosses { get; } = new();   // центры кластеров
    public bool UnitCircle { get; set; }

    public void Draw(ICanvas canvas, RectF rect)
    {
        canvas.FillColor = Colors.White;
        canvas.FillRectangle(rect);

        canvas.FontSize = 13;
        canvas.FontColor = Colors.Black;
        canvas.DrawString(Title, rect.X, rect.Y + 2, rect.Width, 20, HAlign.Center, VAlign.Top);

        // Область построения: квадрат, симметричный относительно нуля
        float top = rect.Y + 26, size = Math.Min(rect.Width - 20, rect.Height - 36);
        var area = new RectF(rect.X + (rect.Width - size) / 2, top, size, size);

        double range = 1;
        foreach (var p in Points) range = Math.Max(range, Math.Max(Math.Abs(p[0]), Math.Abs(p[1])));
        foreach (var v in Vectors) range = Math.Max(range, Math.Max(Math.Abs(v.X), Math.Abs(v.Y)));
        foreach (var c in Crosses) range = Math.Max(range, Math.Max(Math.Abs(c.X), Math.Abs(c.Y)));
        range *= 1.15;

        PointF Map(double x, double y) => new(
            (float)(area.Center.X + x / range * area.Width / 2),
            (float)(area.Center.Y - y / range * area.Height / 2));

        // Рамка и оси
        canvas.StrokeColor = Colors.LightGray;
        canvas.StrokeSize = 1;
        canvas.DrawRectangle(area);
        canvas.StrokeColor = Colors.DarkGray;
        canvas.DrawLine(Map(-range, 0), Map(range, 0));
        canvas.DrawLine(Map(0, -range), Map(0, range));

        // Подписи шкалы на концах осей
        canvas.FontSize = 10;
        canvas.FontColor = Colors.Gray;
        string r = (range / 1.15).ToString("0.##");
        var right = Map(range / 1.15, 0);
        var up = Map(0, range / 1.15);
        canvas.DrawLine(right.X, right.Y - 4, right.X, right.Y + 4);
        canvas.DrawLine(up.X - 4, up.Y, up.X + 4, up.Y);
        canvas.DrawString(r, right.X - 20, right.Y + 4, 40, 14, HAlign.Center, VAlign.Top);
        canvas.DrawString(r, up.X + 6, up.Y - 7, 40, 14, HAlign.Left, VAlign.Center);

        if (UnitCircle)
        {
            canvas.StrokeColor = Colors.LightGray;
            canvas.StrokeDashPattern = new float[] { 3, 3 };
            var c = Map(0, 0);
            float rad = (float)(area.Width / 2 / range);
            canvas.DrawEllipse(c.X - rad, c.Y - rad, 2 * rad, 2 * rad);
            canvas.StrokeDashPattern = null!;
        }

        // Векторы весов
        foreach (var v in Vectors)
        {
            var o = Map(0, 0);
            var e = Map(v.X, v.Y);
            canvas.StrokeColor = v.Color;
            canvas.StrokeSize = v.Dashed ? 1.5f : 2.5f;
            canvas.StrokeDashPattern = v.Dashed ? new float[] { 4, 3 } : null!;
            canvas.DrawLine(o, e);
            canvas.StrokeDashPattern = null!;

            // Наконечник стрелки
            double ang = Math.Atan2(e.Y - o.Y, e.X - o.X);
            for (int s = -1; s <= 1; s += 2)
            {
                double a = ang + Math.PI + s * 0.4;
                canvas.DrawLine(e, new PointF((float)(e.X + 10 * Math.Cos(a)), (float)(e.Y + 10 * Math.Sin(a))));
            }

            canvas.FontSize = 12;
            canvas.FontColor = v.Color;
            canvas.DrawString(v.Label, e.X + 4, e.Y - 16, 60, 14, HAlign.Left, VAlign.Top);
        }

        // Объекты
        for (int i = 0; i < Points.Length; i++)
        {
            var pt = Map(Points[i][0], Points[i][1]);
            canvas.FillColor = ClusterColor(Clusters?[i] ?? -1);
            canvas.FillCircle(pt, 4.5f);
            canvas.StrokeColor = Colors.White;
            canvas.StrokeSize = 1;
            canvas.DrawCircle(pt, 4.5f);
        }

        // Центры кластеров — крестики
        foreach (var c in Crosses)
        {
            var pt = Map(c.X, c.Y);
            canvas.StrokeColor = c.Color;
            canvas.StrokeSize = 2.5f;
            canvas.DrawLine(pt.X - 7, pt.Y - 7, pt.X + 7, pt.Y + 7);
            canvas.DrawLine(pt.X - 7, pt.Y + 7, pt.X + 7, pt.Y - 7);
        }
    }
}
