"""The interactive charts on the dashboard's performance page (built with Altair).

Colour rules used here:
  - Different lines get clearly different hues, always in the same order.
  - The confusion matrix uses one hue, where a stronger colour means a larger share.
  - Text is never coloured; lines are also named at their right-hand end.
"""
import altair as alt
import pandas as pd

# One set of colours for a light page and one for a dark page.
PALETTE = {
    "light": {"series": ["#257de0", "#f47230", "#00b894"], "ink": "#1c1b18", "muted": "#6f6c63",
              "grid": "#e0dccf", "surface": "#f7f5ef", "ramp": ["#cce3fd", "#0e3d7e"]},
    "dark": {"series": ["#338ced", "#e76624", "#00a888"], "ink": "#efefef", "muted": "#9c9c9c",
             "grid": "#262626", "surface": "#0a0a0a", "ramp": ["#0e3d7e", "#84b9f3"]},
}
CATEGORIES = ["Nothing", "Smoke only", "Fire only", "Fire + smoke"]


def line_chart(table, names, mode, y_title, y_domain=None, value_format=".3f", marker=None):
    """Lines over the training epochs. `table` has one column 'epoch' plus one column
    per entry of `names`. Hovering shows the exact values for that epoch."""
    colours = PALETTE[mode]
    long = table.melt("epoch", value_vars=names, var_name="series", value_name="value")
    colour = alt.Color("series:N", scale=alt.Scale(domain=names, range=colours["series"][:len(names)]),
                       legend=alt.Legend(title=None, orient="top", labelColor=colours["muted"]))
    x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(grid=False, tickMinStep=1, labelColor=colours["muted"],
                                                      titleColor=colours["muted"]),
              scale=alt.Scale(domain=[1, int(table["epoch"].max()) + 6], nice=False))
    y = alt.Y("value:Q", title=y_title, scale=alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=False),
              axis=alt.Axis(gridColor=colours["grid"], labelColor=colours["muted"], titleColor=colours["muted"]))
    base = alt.Chart(long)
    lines = base.mark_line(strokeWidth=2).encode(x=x, y=y, color=colour)

    # Name each line at its last point, so colour is not the only way to tell them apart.
    last = long[long["epoch"] == long["epoch"].max()]
    end_labels = alt.Chart(last).mark_text(align="left", dx=6, fontSize=11, color=colours["ink"]).encode(
        x="epoch:Q", y="value:Q", text="series:N")

    # Crosshair: the nearest epoch under the mouse, with all values in one tooltip.
    nearest = alt.selection_point(nearest=True, on="pointerover", fields=["epoch"], empty=False)
    tooltip = [alt.Tooltip("epoch:Q", title="Epoch")] + [alt.Tooltip(f"{n}:Q", format=value_format) for n in names]
    crosshair = alt.Chart(table).mark_rule(color=colours["muted"], strokeWidth=1).encode(
        x="epoch:Q", tooltip=tooltip,
        opacity=alt.condition(nearest, alt.value(0.6), alt.value(0))).add_params(nearest)
    points = base.mark_point(size=70, filled=True, stroke=colours["surface"], strokeWidth=2).encode(
        x="epoch:Q", y="value:Q", color=colour,
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)))

    layers = [lines, end_labels, crosshair, points]
    if marker:  # a dashed line marking an event, e.g. where fine-tuning started
        epoch, text = marker
        note = pd.DataFrame({"epoch": [epoch], "text": [text]})
        layers.append(alt.Chart(note).mark_rule(strokeDash=[4, 4], color=colours["muted"]).encode(x="epoch:Q"))
        layers.append(alt.Chart(note).mark_text(align="right", dx=-6, dy=8, baseline="top", fontSize=11,
                                                color=colours["muted"]).encode(
            x="epoch:Q", y=alt.value(0), text="text:N"))
    return alt.layer(*layers).properties(height=300).configure_view(strokeWidth=0)


def confusion_chart(matrix, mode):
    """Heatmap of true category (rows) against predicted category (columns).
    Colour = share of that row, so each row is comparable; the number is the image count."""
    colours = PALETTE[mode]
    rows = []
    for i, true_name in enumerate(CATEGORIES):
        total = max(sum(matrix[i]), 1)
        for j, predicted_name in enumerate(CATEGORIES):
            rows.append({"True": true_name, "Predicted": predicted_name, "Images": matrix[i][j],
                         "Share of true category": matrix[i][j] / total})
    table = pd.DataFrame(rows)
    axis = dict(labelColor=colours["muted"], titleColor=colours["muted"], labelLimit=160, labelFontSize=12,
                labelOverlap=False, domain=False, ticks=False)
    base = alt.Chart(table).encode(
        x=alt.X("Predicted:N", sort=CATEGORIES, title="Predicted", axis=alt.Axis(labelAngle=0, orient="top", **axis)),
        y=alt.Y("True:N", sort=CATEGORIES, title="True", axis=alt.Axis(**axis)),
        tooltip=["True", "Predicted", "Images", alt.Tooltip("Share of true category:Q", format=".1%")])
    cells = base.mark_rect(stroke=colours["surface"], strokeWidth=3, cornerRadius=4).encode(
        color=alt.Color("Share of true category:Q", scale=alt.Scale(domain=[0, 1], range=colours["ramp"]),
                        legend=alt.Legend(title="Share of row", format=".0%", labelColor=colours["muted"],
                                          titleColor=colours["muted"])))
    # The number sits on a strongly coloured cell when the share is high, so it switches
    # to the ink that contrasts with that colour.
    on_strong_cell = "#ffffff" if mode == "light" else "#0b0b0b"
    numbers = base.mark_text(fontSize=14, fontWeight="bold").encode(
        text=alt.Text("Images:Q", format=","),
        color=alt.condition("datum['Share of true category'] > 0.5", alt.value(on_strong_cell),
                            alt.value(colours["ink"])))
    return (cells + numbers).properties(height=320).configure_view(strokeWidth=0)
