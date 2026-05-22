import { useEffect, useState } from 'react';

const api = async (path) => {
  const response = await fetch(path, {
    headers: {
      Accept: 'application/json',
    },
  });

  if (!response.ok) {
    throw new Error(`Request failed for ${path}: ${response.status}`);
  }

  return response.json();
};

const formatNumber = (value, digits = 1) => {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return 'n/a';
  }

  return Number(value).toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
};

const formatDate = (value) => {
  if (!value) {
    return 'n/a';
  }

  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return 'n/a';
  }

  return date.toLocaleDateString('en-GB', {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
  });
};

const titleCase = (value) => value.replace(/_/g, ' ');

const Tooltip = ({ text }) => (
  <button className="tooltip-btn" type="button" aria-label={text} data-tooltip={text}>
    i
  </button>
);

const MetricCard = ({ label, value, sub, tip }) => (
  <div className="metric-card" title={tip || label}>
    <div className="metric-top">
      <span className="metric-label">{label}</span>
      {tip ? <Tooltip text={tip} /> : null}
    </div>
    <div className="metric-value">{value}</div>
    {sub ? <div className="metric-sub">{sub}</div> : null}
  </div>
);

const SectionHeader = ({ kicker, title, subtitle, tip }) => (
  <div className="section-head">
    <div>
      <div className="section-kicker">
        <span>{kicker}</span>
        {tip ? <Tooltip text={tip} /> : null}
      </div>
      <h2 className="section-title">{title}</h2>
      {subtitle ? <p className="section-subtitle">{subtitle}</p> : null}
    </div>
    <div className="section-menu">≡</div>
  </div>
);

const InfoChip = ({ label, value, tip }) => (
  <span className="info-chip" title={tip || label}>
    <strong>{label}</strong>
    {value}
  </span>
);

const ROUTES = [
  { path: '/', label: 'Overview', kicker: 'Overview' },
  { path: '/eda', label: 'EDA', kicker: 'Exploratory Data Analysis' },
  { path: '/model-quality', label: 'Model Quality', kicker: 'Model Quality' },
  { path: '/realtime', label: 'Realtime', kicker: 'Realtime Prediction' },
  { path: '/sources', label: 'Sources', kicker: 'Dataset Sources' },
];

const normalizeRoute = (pathname) => {
  const cleaned = pathname.replace(/\/+$/, '') || '/';
  return ROUTES.some((route) => route.path === cleaned) ? cleaned : '/';
};

const useRouteState = () => {
  const [route, setRoute] = useState(() => normalizeRoute(window.location.pathname));

  useEffect(() => {
    const handlePopState = () => setRoute(normalizeRoute(window.location.pathname));
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, []);

  const navigate = (nextPath) => {
    const normalized = normalizeRoute(nextPath);
    if (normalized === route) {
      window.scrollTo({ top: 0, behavior: 'smooth' });
      return;
    }

    window.history.pushState({}, '', normalized);
    setRoute(normalized);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return { route, navigate };
};

const percentile = (sorted, p) => {
  if (!sorted.length) {
    return null;
  }

  const position = (sorted.length - 1) * p;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);

  if (lower === upper) {
    return sorted[lower];
  }

  return sorted[lower] * (upper - position) + sorted[upper] * (position - lower);
};

const buildBoxplotStats = (values) => {
  if (!values.length) {
    return null;
  }

  const sorted = [...values].map(Number).filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) {
    return null;
  }

  const q1 = percentile(sorted, 0.25);
  const median = percentile(sorted, 0.5);
  const q3 = percentile(sorted, 0.75);
  const iqr = q3 - q1;
  const lowerFence = q1 - 1.5 * iqr;
  const upperFence = q3 + 1.5 * iqr;
  const whiskerMin = sorted.find((value) => value >= lowerFence) ?? sorted[0];
  const whiskerMax = [...sorted].reverse().find((value) => value <= upperFence) ?? sorted[sorted.length - 1];

  return {
    min: sorted[0],
    q1,
    median,
    q3,
    max: sorted[sorted.length - 1],
    whiskerMin,
    whiskerMax,
    outliers: sorted.filter((value) => value < lowerFence || value > upperFence),
  };
};

const buildBins = (values, bins = 18, bounds = null) => {
  if (!values.length) {
    return [];
  }

  const min = bounds?.min ?? Math.min(...values);
  const max = bounds?.max ?? Math.max(...values);
  const range = Math.max(max - min, 1);
  const bucketSize = range / bins;
  const result = Array.from({ length: bins }, (_, index) => ({
    start: min + index * bucketSize,
    end: min + (index + 1) * bucketSize,
    count: 0,
  }));

  values.forEach((value) => {
    const index = Math.min(Math.floor((value - min) / bucketSize), bins - 1);
    result[index].count += 1;
  });

  return result;
};

const DistributionChart = ({ distribution }) => {
  const day = distribution?.day || {};
  const night = distribution?.night || {};
  const dayValues = day.values || [];
  const nightValues = night.values || [];

  if (!dayValues.length || !nightValues.length) {
    return <div className="empty-state">No distribution data available.</div>;
  }

  const width = 1100;
  const height = 340;
  const pad = { top: 28, right: 24, bottom: 54, left: 60 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;

  const combined = [...dayValues, ...nightValues];
  const min = Math.min(...combined);
  const max = Math.max(...combined);
  const range = Math.max(max - min, 1);
  const bins = buildBins(combined, Math.max(28, Math.ceil(range / 0.5)), { min, max });
  const binWidth = plotWidth / bins.length;

  const dayBins = buildBins(dayValues, bins.length, { min, max });
  const nightBins = buildBins(nightValues, bins.length, { min, max });
  const maxCount = Math.max(
    ...dayBins.map((bin) => bin.count),
    ...nightBins.map((bin) => bin.count),
    1,
  );

  const tickStep = range <= 12 ? 1 : 2;
  const startTick = Math.ceil(min);
  const endTick = Math.floor(max);
  const ticks = [];
  for (let tick = startTick; tick <= endTick; tick += tickStep) {
    ticks.push(tick);
  }

  const minorGrid = [];
  for (let tick = Math.ceil(min); tick <= Math.floor(max); tick += 1) {
    minorGrid.push(tick);
  }

  const grid = [0, 0.25, 0.5, 0.75, 1].map((ratio, index) => {
    const y = pad.top + plotHeight - ratio * plotHeight;
    const value = ratio * maxCount;
    return (
      <g key={`grid-${index}`}>
        <line x1={pad.left} y1={y} x2={pad.left + plotWidth} y2={y} stroke="rgba(112, 128, 144, 0.14)" />
        <text x={pad.left - 10} y={y + 4} textAnchor="end" className="chart-axis-label">
          {formatNumber(value, 0)}
        </text>
      </g>
    );
  });

  const dayBars = dayBins.map((bin, index) => {
    const x = pad.left + index * binWidth;
    const barHeight = (bin.count / maxCount) * plotHeight;
    const y = pad.top + plotHeight - barHeight;
    return <rect key={`day-${index}`} x={x} y={y} width={binWidth} height={barHeight} rx="2" fill="rgba(207, 76, 76, 0.52)" />;
  });

  const nightBars = nightBins.map((bin, index) => {
    const x = pad.left + index * binWidth;
    const barHeight = (bin.count / maxCount) * plotHeight;
    const y = pad.top + plotHeight - barHeight;
    return <rect key={`night-${index}`} x={x} y={y} width={binWidth} height={barHeight} rx="2" fill="rgba(52, 108, 169, 0.50)" />;
  });

  return (
    <div className="chart-card">
      <div className="chart-toolbar">
        <div>
          <div className="chart-title">Distribution frequency LST Day and Night</div>
          <div className="chart-subtitle">Dense x-axis labels with continuous bars for easier reading.</div>
        </div>
        <div className="chart-legend">
          <span><i className="legend-dot legend-day" />Day</span>
          <span><i className="legend-dot legend-night" />Night</span>
        </div>
      </div>

      <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="LST distribution chart" xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width={width} height={height} rx="18" fill="#ffffff" />
        {minorGrid.map((tick) => {
          const x = pad.left + ((tick - min) / range) * plotWidth;
          return <line key={`minor-${tick}`} x1={x} y1={pad.top} x2={x} y2={pad.top + plotHeight} stroke="rgba(112, 128, 144, 0.06)" />;
        })}
        <g>{grid}</g>
        {ticks.map((tick, index) => {
          const x = pad.left + ((tick - min) / range) * plotWidth;
          return (
            <g key={`tick-${index}`}>
              <line x1={x} y1={pad.top + plotHeight} x2={x} y2={pad.top + plotHeight + 5} stroke="rgba(112, 128, 144, 0.35)" />
              <text x={x} y={height - 16} textAnchor="middle" className="chart-axis-label">
                {formatNumber(tick, 1)}
              </text>
            </g>
          );
        })}
        {nightBars}
        {dayBars}
        <text x={pad.left} y="18" className="chart-top-label">Day mean {formatNumber(day.mean, 1)}°C · median {formatNumber(day.median, 1)}°C · Night mean {formatNumber(night.mean, 1)}°C · median {formatNumber(night.median, 1)}°C</text>
      </svg>

      <div className="chart-meta-row">
        <InfoChip label="Day min/max" value={`${formatNumber(day.min, 1)} → ${formatNumber(day.max, 1)}°C`} tip="Minimum and maximum observed LST Day values." />
        <InfoChip label="Night min/max" value={`${formatNumber(night.min, 1)} → ${formatNumber(night.max, 1)}°C`} tip="Minimum and maximum observed LST Night values." />
        <InfoChip label="Day std" value={formatNumber(day.std, 2)} tip="Standard deviation of the day-time distribution." />
        <InfoChip label="Night std" value={formatNumber(night.std, 2)} tip="Standard deviation of the night-time distribution." />
      </div>
    </div>
  );
};

const CloudHeatmap = ({ cloudMap }) => {
  const months = cloudMap?.months || [];
  const rows = cloudMap?.heatmap || [];

  if (!months.length || !rows.length) {
    return <div className="empty-state">No cloud map data available.</div>;
  }

  const width = 1100;
  const rowHeight = 26;
  const headerHeight = 34;
  const leftPad = 76;
  const topPad = 16;
  const height = topPad + headerHeight + rows.length * rowHeight + 20;
  const cellWidth = (width - leftPad - 20) / months.length;

  const colorForRatio = (ratio) => {
    if (ratio === null || ratio === undefined) {
      return '#f2f4f7';
    }

    const t = Math.max(0, Math.min(1, ratio));
    const greenStop = [124, 176, 92];
    const creamStop = [247, 240, 224];
    const redStop = [214, 90, 84];

    const lerp = (start, end, alpha) => Math.round(start + (end - start) * alpha);
    const blend = (start, end, alpha) => [
      lerp(start[0], end[0], alpha),
      lerp(start[1], end[1], alpha),
      lerp(start[2], end[2], alpha),
    ];

    const [red, green, blue] = t <= 0.5
      ? blend(greenStop, creamStop, t / 0.5)
      : blend(creamStop, redStop, (t - 0.5) / 0.5);

    return `rgb(${red}, ${green}, ${blue})`;
  };

  return (
    <div className="chart-card">
      <div className="chart-toolbar">
        <div>
          <div className="chart-title">Cloud cluster map by month</div>
          <div className="chart-subtitle">Monthly observed ratio from 2010 onward. Darker cells indicate more cloud-gapped or interpolated days.</div>
        </div>
        <div className="chart-legend heatmap-legend">
          <span><i className="legend-swatch low" />0% cloud</span>
          <span><i className="legend-swatch high" />100% cloud</span>
        </div>
      </div>

      <svg className="chart-svg heatmap-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Monthly cloud heatmap" xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width={width} height={height} rx="18" fill="#ffffff" />

        {months.map((month, index) => (
          <text key={month} x={leftPad + index * cellWidth + cellWidth / 2} y={topPad + 20} textAnchor="middle" className="chart-axis-label heatmap-month">
            {month}
          </text>
        ))}

        {rows.map((row, rowIndex) => (
          <g key={row.year}>
            <text x="14" y={topPad + headerHeight + rowIndex * rowHeight + 17} className="chart-axis-label heatmap-year">
              {row.year}
            </text>
            {row.values.map((cell, monthIndex) => {
              const x = leftPad + monthIndex * cellWidth;
              const y = topPad + headerHeight + rowIndex * rowHeight;
              const ratio = cell ? cell.cloud_ratio : null;
              const label = cell ? `${Math.round(cell.cloud_ratio * 100)}% cloud` : 'n/a';
              return (
                <g key={`${row.year}-${monthIndex}`}>
                  <rect
                    x={x + 1}
                    y={y + 2}
                    width={cellWidth - 2}
                    height={rowHeight - 4}
                    rx="4"
                    fill={colorForRatio(ratio)}
                    stroke="rgba(44, 107, 140, 0.08)"
                  >
                    <title>{`${row.year} ${months[monthIndex]} · ${label}${cell ? ` · observed ${cell.observed_days} · interpolated ${cell.interpolated_days}` : ''}`}</title>
                  </rect>
                  <text x={x + cellWidth / 2} y={y + 18} textAnchor="middle" className="heatmap-label">
                    {cell ? `${Math.round(cell.cloud_ratio * 100)}%` : 'n/a'}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
      </svg>

      <div className="chart-meta-row">
        <InfoChip label="Years" value={`${rows[0].year} → ${rows[rows.length - 1].year}`} tip="The heatmap spans every month from the first available year to the latest available year." />
        <InfoChip label="Cell meaning" value="Observed ratio" tip="Higher values mean more days in that month were interpolated or cloud-gapped." />
        <InfoChip label="Readability" value="Hover cells" tip="Hover any cell to see the exact monthly ratio and counts." />
      </div>
    </div>
  );
};

const MonthlyValidChart = ({ notebook }) => {
  const months = notebook?.months || [];
  const valid = notebook?.monthly_valid || {};
  const day = valid.day || [];
  const night = valid.night || [];

  if (!months.length || !day.length || !night.length) {
    return <div className="empty-state">No monthly valid-observation data available.</div>;
  }

  const width = 1100;
  const height = 340;
  const pad = { top: 30, right: 22, bottom: 58, left: 56 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const maxCount = Math.max(...day, ...night, 1);
  const groupWidth = plotWidth / months.length;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((ratio, index) => {
    const value = Math.round(ratio * maxCount);
    const y = pad.top + plotHeight - ratio * plotHeight;
    return (
      <g key={`valid-grid-${index}`}>
        <line x1={pad.left} y1={y} x2={pad.left + plotWidth} y2={y} stroke="rgba(112, 128, 144, 0.14)" />
        <text x={pad.left - 10} y={y + 4} textAnchor="end" className="chart-axis-label">
          {value}
        </text>
      </g>
    );
  });

  return (
    <div className="chart-card">
      <div className="chart-toolbar">
        <div>
          <div className="chart-title">Distribusi Observasi Valid per Bulan</div>
          <div className="chart-subtitle">Observed day and night counts by month, shown side by side to reveal the seasonal pattern.</div>
        </div>
        <div className="chart-legend">
          <span><i className="legend-dot legend-day" />Day</span>
          <span><i className="legend-dot legend-night" />Night</span>
        </div>
      </div>

      <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Monthly valid observations chart" xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width={width} height={height} rx="18" fill="#ffffff" />
        <g>{yTicks}</g>
        {months.map((month, index) => {
          const x = pad.left + index * groupWidth;
          const dayHeight = (day[index] / maxCount) * plotHeight;
          const nightHeight = (night[index] / maxCount) * plotHeight;
          const dayX = x + groupWidth * 0.16;
          const nightX = x + groupWidth * 0.52;
          return (
            <g key={month}>
              <rect x={dayX} y={pad.top + plotHeight - dayHeight} width={groupWidth * 0.28} height={dayHeight} rx="3" fill="rgba(207, 76, 76, 0.84)" />
              <rect x={nightX} y={pad.top + plotHeight - nightHeight} width={groupWidth * 0.28} height={nightHeight} rx="3" fill="rgba(52, 108, 169, 0.84)" />
              <text x={x + groupWidth / 2} y={height - 16} textAnchor="middle" className="chart-axis-label">
                {month}
              </text>
              <text x={dayX + groupWidth * 0.14} y={pad.top + plotHeight - dayHeight - 6} textAnchor="middle" className="chart-value-label">
                {day[index]}
              </text>
              <text x={nightX + groupWidth * 0.14} y={pad.top + plotHeight - nightHeight - 6} textAnchor="middle" className="chart-value-label">
                {night[index]}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

const MonthlyBoxplotChart = ({ notebook }) => {
  const months = notebook?.months || [];
  const series = notebook?.monthly_boxplot || [];
  const stats = series.map((item) => ({
    month: item.month,
    stats: buildBoxplotStats(item.values || []),
  }));
  const allValues = series.flatMap((item) => item.values || []);

  if (!months.length || !allValues.length) {
    return <div className="empty-state">No box plot data available.</div>;
  }

  const width = 1100;
  const height = 360;
  const pad = { top: 28, right: 18, bottom: 58, left: 56 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const minValue = Math.min(...allValues);
  const maxValue = Math.max(...allValues);
  const valueRange = Math.max(maxValue - minValue, 1);
  const groupWidth = plotWidth / months.length;
  const yScale = (value) => pad.top + plotHeight - ((value - minValue) / valueRange) * plotHeight;

  return (
    <div className="chart-card">
      <div className="chart-toolbar">
        <div>
          <div className="chart-title">LST Day box plot by month</div>
          <div className="chart-subtitle">Distribution summary with median, interquartile range, whiskers, and outliers.</div>
        </div>
        <div className="chart-legend">
          <span><i className="legend-dot legend-day" />Day</span>
        </div>
      </div>

      <svg className="chart-svg" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Monthly LST Day box plot" xmlns="http://www.w3.org/2000/svg">
        <rect x="0" y="0" width={width} height={height} rx="18" fill="#ffffff" />

        {[0, 0.25, 0.5, 0.75, 1].map((ratio, index) => {
          const y = pad.top + plotHeight - ratio * plotHeight;
          const value = minValue + ratio * valueRange;
          return (
            <g key={`box-grid-${index}`}>
              <line x1={pad.left} y1={y} x2={pad.left + plotWidth} y2={y} stroke="rgba(112, 128, 144, 0.14)" />
              <text x={pad.left - 10} y={y + 4} textAnchor="end" className="chart-axis-label">
                {formatNumber(value, 1)}
              </text>
            </g>
          );
        })}

        {stats.map(({ month, stats: itemStats }, index) => {
          if (!itemStats) {
            return null;
          }

          const centerX = pad.left + index * groupWidth + groupWidth / 2;
          const boxWidth = groupWidth * 0.42;
          const boxLeft = centerX - boxWidth / 2;
          const q1Y = yScale(itemStats.q1);
          const q3Y = yScale(itemStats.q3);
          const medianY = yScale(itemStats.median);
          const whiskerMinY = yScale(itemStats.whiskerMin);
          const whiskerMaxY = yScale(itemStats.whiskerMax);
          const outliers = itemStats.outliers || [];

          return (
            <g key={month}>
              <line x1={centerX} y1={whiskerMaxY} x2={centerX} y2={whiskerMinY} stroke="rgba(71, 85, 105, 0.75)" strokeWidth="1.5" />
              <line x1={centerX - boxWidth * 0.35} y1={whiskerMaxY} x2={centerX + boxWidth * 0.35} y2={whiskerMaxY} stroke="rgba(71, 85, 105, 0.75)" strokeWidth="1.5" />
              <line x1={centerX - boxWidth * 0.35} y1={whiskerMinY} x2={centerX + boxWidth * 0.35} y2={whiskerMinY} stroke="rgba(71, 85, 105, 0.75)" strokeWidth="1.5" />
              <rect x={boxLeft} y={q3Y} width={boxWidth} height={Math.max(q1Y - q3Y, 1)} rx="4" fill="rgba(207, 76, 76, 0.48)" stroke="rgba(207, 76, 76, 0.9)" />
              <line x1={boxLeft} y1={medianY} x2={boxLeft + boxWidth} y2={medianY} stroke="#f59e0b" strokeWidth="2" />
              {outliers.map((value, outlierIndex) => (
                <circle
                  key={`${month}-outlier-${outlierIndex}`}
                  cx={centerX + ((outlierIndex % 3) - 1) * 5}
                  cy={yScale(value)}
                  r="2.8"
                  fill="#ef4444"
                  stroke="#ffffff"
                  strokeWidth="0.8"
                />
              ))}
              <text x={centerX} y={height - 16} textAnchor="middle" className="chart-axis-label">
                {months[index]}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

const DtdScatterChart = ({ dtdScatter }) => {
  const points = dtdScatter?.points || [];
  if (!points.length) {
    return <div className="empty-state">No DTD scatter data available.</div>;
  }

  const yearMin = dtdScatter.year_min || new Date(points[0].date).getFullYear();
  const yearMax = dtdScatter.year_max || new Date(points[points.length - 1].date).getFullYear();
  const width = Math.max(1800, (yearMax - yearMin + 1) * 120);
  const height = 420;
  const pad = { top: 34, right: 18, bottom: 52, left: 64 };
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const minDate = new Date(points[0].date);
  const maxDate = new Date(points[points.length - 1].date);
  const minValue = Math.min(...points.map((point) => point.dtd), dtdScatter.lower_2sigma ?? Infinity) - 1.5;
  const maxValue = Math.max(...points.map((point) => point.dtd), dtdScatter.upper_2sigma ?? -Infinity) + 1.5;
  const valueRange = Math.max(maxValue - minValue, 1);

  const xScale = (dateValue) => {
    const date = new Date(dateValue);
    return pad.left + ((date - minDate) / Math.max(maxDate - minDate, 1)) * plotWidth;
  };

  const yScale = (value) => pad.top + plotHeight - ((value - minValue) / valueRange) * plotHeight;

  const yearTicks = [];
  for (let year = yearMin; year <= yearMax; year += 1) {
    yearTicks.push(year);
  }

  return (
    <div className="chart-card">
      <div className="chart-toolbar">
        <div>
          <div className="chart-title">DTD scatter, mean, and 2σ outliers</div>
          <div className="chart-subtitle">Scrollable side to side so the year span stays readable from 2010 onward.</div>
        </div>
        <div className="chart-legend">
          <span><i className="legend-dot legend-night" />Observed / interpolated points</span>
          <span><i className="legend-swatch high" />Outliers</span>
        </div>
      </div>

      <div className="chart-scroll-shell">
        <svg className="chart-svg dtd-svg" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="DTD scatter plot" xmlns="http://www.w3.org/2000/svg">
          <rect x="0" y="0" width={width} height={height} rx="18" fill="#ffffff" />

          {[dtdScatter.lower_2sigma, dtdScatter.mean, dtdScatter.upper_2sigma].filter((value) => value !== null && value !== undefined).map((value, index) => {
            const y = yScale(value);
            const color = index === 1 ? '#f59e0b' : '#ef4444';
            const label = index === 1 ? `Mean ${formatNumber(value, 2)}°C` : `${index === 0 ? '-' : '+'}2σ ${formatNumber(value, 2)}°C`;
            return (
              <g key={`dtd-line-${index}`}>
                <line x1={pad.left} y1={y} x2={pad.left + plotWidth} y2={y} stroke={color} strokeWidth={index === 1 ? '2' : '1.2'} strokeDasharray={index === 1 ? '0' : '8 6'} />
                <text x={pad.left + plotWidth - 8} y={y - 4} textAnchor="end" className="chart-axis-label" fill={color}>
                  {label}
                </text>
              </g>
            );
          })}

          {yearTicks.map((year) => {
            const x = xScale(`${year}-01-01`);
            return (
              <g key={`year-${year}`}>
                <line x1={x} y1={pad.top} x2={x} y2={pad.top + plotHeight} stroke="rgba(112, 128, 144, 0.08)" />
                <text x={x + 2} y={height - 16} textAnchor="start" className="chart-axis-label">
                  {year}
                </text>
              </g>
            );
          })}

          {[0, 0.25, 0.5, 0.75, 1].map((ratio, index) => {
            const y = pad.top + plotHeight - ratio * plotHeight;
            const value = minValue + ratio * valueRange;
            return (
              <g key={`dtd-grid-${index}`}>
                <line x1={pad.left} y1={y} x2={pad.left + plotWidth} y2={y} stroke="rgba(112, 128, 144, 0.14)" />
                <text x={pad.left - 10} y={y + 4} textAnchor="end" className="chart-axis-label">
                  {formatNumber(value, 1)}
                </text>
              </g>
            );
          })}

          {points.map((point) => {
            const x = xScale(point.date);
            const y = yScale(point.dtd);
            const fill = point.is_outlier ? '#ef4444' : (point.is_observed ? 'rgba(109, 40, 217, 0.5)' : 'rgba(56, 189, 248, 0.42)');
            return (
              <circle
                key={point.date}
                cx={x}
                cy={y}
                r={point.is_outlier ? 3.8 : 2.1}
                fill={fill}
                stroke={point.is_outlier ? '#7f1d1d' : 'transparent'}
                strokeWidth={point.is_outlier ? '0.8' : '0'}
              >
                <title>{`${point.date} · DTD ${formatNumber(point.dtd, 2)}°C · ${point.source || 'n/a'}${point.is_outlier ? ' · outlier' : ''}`}</title>
              </circle>
            );
          })}
        </svg>
      </div>
    </div>
  );
};

const ModelComparison = ({ modeling, distribution }) => {
  const dayMean = distribution?.day?.mean || 1;
  const [expandedHorizon, setExpandedHorizon] = useState(null);

  const calculateAccuracy = (mae) => {
    if (!mae || !dayMean) return 0;
    return Math.max(0, Math.min(100, 100 * (1 - mae / dayMean)));
  };

  const rows = Object.entries(modeling.horizons).map(([horizon, payload]) => {
    const rf = payload.results['Random Forest'];
    const efs = payload.results.EFS;
    const rfAccuracy = calculateAccuracy(rf.obs_MAE);
    const efsAccuracy = calculateAccuracy(efs.obs_MAE);
    const consensus = payload.best_model;
    const explanations = payload.explanations || {};

    return {
      horizon,
      payload,
      rf,
      efs,
      rfAccuracy,
      efsAccuracy,
      consensus,
      explanations,
    };
  });

  const allConsensus = rows.every((row) => row.consensus === rows[0].consensus);
  const consensusModel = rows[0].consensus;

  return (
    <section className="panel">
      <SectionHeader
        kicker="Model Quality"
        title="Explainable AI Dashboard"
        subtitle="Executive summary with prediction accuracy and operational details for RF/EFS model comparison."
        tip="Accuracy is calculated as 100 × (1 - MAE / mean(Y)), where mean(Y) is the historical average. All metrics are observed-only."
      />

      <div className="xai-executive-section">
        <div className="xai-consensus">
          <div className={`xai-consensus-badge ${allConsensus ? 'agree' : 'disagree'}`}>
            {allConsensus ? '✓ Model Consensus' : '◐ Mixed Opinion'}
          </div>
          <div className="xai-consensus-text">
            {allConsensus
              ? `All horizons favor ${consensusModel} for operational deployment.`
              : 'Models disagree on best strategy. See details per horizon.'}
          </div>
        </div>
      </div>

      <div className="xai-leaderboard">
        <div className="xai-leaderboard-title">Prediction Accuracy by Horizon</div>
        {rows.map(({ horizon, rfAccuracy, efsAccuracy, consensus }) => (
          <div key={horizon} className="xai-leaderboard-row">
            <div className="xai-leaderboard-horizon">{horizon}</div>
            <div className="xai-leaderboard-bars">
              <div className={`xai-accuracy-bar rf ${consensus === 'Random Forest' ? 'winner' : ''}`}>
                <div className="xai-accuracy-fill" style={{ width: `${rfAccuracy}%` }} />
                <span className="xai-accuracy-label">{formatNumber(rfAccuracy, 1)}%</span>
              </div>
              <div className={`xai-accuracy-bar efs ${consensus === 'EFS' ? 'winner' : ''}`}>
                <div className="xai-accuracy-fill" style={{ width: `${efsAccuracy}%` }} />
                <span className="xai-accuracy-label">{formatNumber(efsAccuracy, 1)}%</span>
              </div>
            </div>
            <button
              className="xai-details-button"
              onClick={() => setExpandedHorizon(expandedHorizon === horizon ? null : horizon)}
              aria-label={`Toggle details for ${horizon}`}
            >
              {expandedHorizon === horizon ? '−' : '+'}
            </button>
          </div>
        ))}
      </div>

      {expandedHorizon && (
        <div className="xai-operational-section">
          <div className="xai-operational-title">Operational Details: {expandedHorizon}</div>
          {rows
            .filter((row) => row.horizon === expandedHorizon)
            .map(({ horizon, explanations }) => (
              <div key={`details-${horizon}`} className="xai-operational-content">
                <div className="xai-subsection">
                  <div className="xai-subsection-title">Random Forest: Top Feature Drivers</div>
                  {explanations['Random Forest']?.feature_importance && explanations['Random Forest'].feature_importance.length > 0 ? (
                    <div className="xai-feature-chart">
                      {explanations['Random Forest'].feature_importance.map((feat) => (
                        <div key={feat.feature} className="xai-feature-row">
                          <div className="xai-feature-name">{feat.feature}</div>
                          <div className="xai-feature-bar">
                            <div className="xai-feature-fill" style={{ width: `${feat.importance_pct}%` }} />
                          </div>
                          <div className="xai-feature-pct">{formatNumber(feat.importance_pct, 1)}%</div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="xai-no-data">Feature importance not available.</div>
                  )}
                </div>

                <div className="xai-subsection">
                  <div className="xai-subsection-title">EFS: Active Fuzzy Rules</div>
                  {explanations['EFS']?.fuzzy_rules && explanations['EFS'].fuzzy_rules.length > 0 ? (
                    <div className="xai-rules-list">
                      {explanations['EFS'].fuzzy_rules.map((rule) => (
                        <div key={rule.rule_id} className="xai-rule-card">
                          <div className="xai-rule-id">Rule {rule.rule_id + 1}</div>
                          <div className="xai-rule-conditions">IF {rule.conditions}</div>
                          <div className="xai-rule-meta">
                            <span>Consequent: {formatNumber(rule.consequent_value, 2)}°C</span>
                            <span>Support: {rule.support}</span>
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="xai-no-data">Fuzzy rules not available.</div>
                  )}
                </div>
              </div>
            ))}
        </div>
      )}

      <div className="xai-note">
        Accuracy is a normalized, business-friendly metric derived from MAE. Feature importance and fuzzy rules provide operational transparency for model decisions.
      </div>
    </section>
  );
};

const RealtimeComparison = ({ realtime, distribution }) => {
  const entries = Object.entries(realtime.predictions);
  const day = distribution?.day || {};
  const q1 = Number(day.q1);
  const q3 = Number(day.q3);
  const dayMean = Number(day.mean) || 25;

  // Fixed scale: 15°C to 30°C for better visibility of normal range
  const scaleMin = 15;
  const scaleMax = 30;

  const clampValue = (value, min, max) => Math.min(Math.max(value, min), max);
  const valueToPercent = (value) => {
    if (!Number.isFinite(value)) {
      return 50;
    }

    return ((clampValue(value, scaleMin, scaleMax) - scaleMin) / Math.max(scaleMax - scaleMin, 1)) * 100;
  };

  const classifyValue = (value) => {
    if (!Number.isFinite(value) || !Number.isFinite(q1) || !Number.isFinite(q3)) {
      return { label: 'Unknown', tone: 'normal', note: 'Distribution bands are unavailable' };
    }

    if (value < q1) {
      return { label: 'Cold anomaly', tone: 'cold', note: `Below Q1 ${formatNumber(q1, 1)}°C` };
    }

    if (value > q3) {
      return { label: 'Hot anomaly', tone: 'hot', note: `Above Q3 ${formatNumber(q3, 1)}°C` };
    }

    return { label: 'Normal', tone: 'normal', note: `Within Q1 ${formatNumber(q1, 1)}°C to Q3 ${formatNumber(q3, 1)}°C` };
  };

  const polarToCartesian = (cx, cy, radius, angle) => {
    const radians = (angle * Math.PI) / 180;
    return {
      x: cx + radius * Math.cos(radians),
      y: cy - radius * Math.sin(radians),
    };
  };

  const describeArc = (cx, cy, radius, startAngle, endAngle) => {
    const start = polarToCartesian(cx, cy, radius, endAngle);
    const end = polarToCartesian(cx, cy, radius, startAngle);
    const largeArcFlag = Math.abs(endAngle - startAngle) <= 180 ? '0' : '1';
    const sweepFlag = endAngle < startAngle ? '0' : '1';
    return `M ${start.x} ${start.y} A ${radius} ${radius} 0 ${largeArcFlag} ${sweepFlag} ${end.x} ${end.y}`;
  };

  const gaugeAngles = {
    start: 180,
    end: 0,
  };
  const arcSpan = gaugeAngles.start - gaugeAngles.end;

  const gaugeBand = (startValue, endValue) => {
    if (!Number.isFinite(startValue) || !Number.isFinite(endValue)) {
      return '';
    }

    const startPercent = valueToPercent(startValue) / 100;
    const endPercent = valueToPercent(endValue) / 100;
    const startAngle = gaugeAngles.start - startPercent * arcSpan;
    const endAngle = gaugeAngles.start - endPercent * arcSpan;
    return describeArc(84, 74, 56, startAngle, endAngle);
  };

  const horizonDescriptions = {
    H1: 'Prediction for tomorrow',
    H3: 'Prediction for 3 days ahead',
    H7: 'Prediction for 7 days ahead',
  };

  const generateScaleLabels = () => {
    const labels = [];
    for (let temp = 15; temp <= 30; temp += 5) {
      const percent = valueToPercent(temp);
      const angle = (gaugeAngles.start - (percent / 100) * arcSpan) * (Math.PI / 180);
      const x = 84 + 70 * Math.cos(angle);
      const y = 74 - 70 * Math.sin(angle);
      labels.push(
        <text key={`label-${temp}`} x={x} y={y} className="forecast-gauge-scale-label" textAnchor="middle" dominantBaseline="middle">
          {temp}°
        </text>
      );
    }
    return labels;
  };

  const q1Label = Number.isFinite(q1) ? formatNumber(q1, 1) : 'n/a';
  const q3Label = Number.isFinite(q3) ? formatNumber(q3, 1) : 'n/a';

  return (
    <section className="panel">
      <SectionHeader
        kicker="Realtime Prediction"
        title="Latest data available in database"
        subtitle="All three horizons displayed side by side with both Random Forest and EFS models for real-time comparison."
        tip="Predictions are generated from the latest feature snapshot available in the database."
      />

      <div className="realtime-meta">
        <InfoChip label="Latest row" value={formatDate(realtime.latest_available)} tip="The most recent database date used as the input reference." />
        <InfoChip label="Reference" value={formatDate(realtime.latest_available)} tip="Latest row date and the base for H+1/H+3/H+7 predictions." />
      </div>

      <div className="forecast-stack-horizontal">
        {entries.map(([horizon, models]) => (
          <div key={horizon} className="forecast-horizon-column">
            <div className="forecast-horizon-header">
              <div className="forecast-horizon-title">{horizonDescriptions[horizon] || horizon}</div>
              <div className="forecast-horizon-subtitle">RF vs EFS comparison</div>
            </div>

            <div className="forecast-models-pair">
              {Object.entries(models).map(([modelName, item]) => {
                const category = classifyValue(item.predicted_value);
                const needlePercent = valueToPercent(item.predicted_value);
                const needleAngle = gaugeAngles.start - (needlePercent / 100) * arcSpan;
                const needlePoint = polarToCartesian(84, 74, 46, needleAngle);
                const coldBand = gaugeBand(scaleMin, q1);
                const normalBand = gaugeBand(q1, q3);
                const hotBand = gaugeBand(q3, scaleMax);

                return (
                  <article key={`${horizon}-${modelName}`} className="forecast-card-compact">
                    <div className="forecast-card-model-label">{modelName}</div>
                    <div className={`forecast-band-badge ${category.tone}`}>{category.label}</div>
                    <div className="forecast-value">{formatNumber(item.predicted_value, 2)}°C</div>
                    <div className="forecast-gauge" aria-label={`${category.label} gauge for ${modelName} ${horizon}`}>
                      <svg className="forecast-gauge-svg" viewBox="0 0 168 98" role="img" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">
                        <path className="forecast-gauge-track" d="M 28 74 A 56 56 0 0 1 140 74" />
                        {coldBand ? <path className="forecast-gauge-segment cold" d={coldBand} /> : null}
                        {normalBand ? <path className="forecast-gauge-segment normal" d={normalBand} /> : null}
                        {hotBand ? <path className="forecast-gauge-segment hot" d={hotBand} /> : null}
                        {generateScaleLabels()}
                        <circle cx="84" cy="74" r="5" className="forecast-gauge-hub" />
                        <line x1="84" y1="74" x2={needlePoint.x} y2={needlePoint.y} className={`forecast-gauge-needle ${category.tone}`} />
                        <circle cx={needlePoint.x} cy={needlePoint.y} r="4.5" className={`forecast-gauge-needle-dot ${category.tone}`} />
                      </svg>
                    </div>
                    <div className="forecast-meta-lines-compact">
                      <div><strong>For:</strong> {formatDate(item.predicted_for_date)}</div>
                      <div><strong>MAE:</strong> {formatNumber(item.quality.MAE_obs, 3)}</div>
                    </div>
                  </article>
                );
              })}
            </div>
          </div>
        ))}
      </div>

      <div className="forecast-legend-shared">
        <div className="forecast-legend-title">Scale & Legend</div>
        <div className="forecast-legend-row">
          <span className="forecast-gauge-legend-item cold">Cold &lt; Q1 {q1Label}°C</span>
          <span className="forecast-gauge-legend-item normal">Normal Q1 {q1Label}°C - Q3 {q3Label}°C</span>
          <span className="forecast-gauge-legend-item hot">Hot &gt; Q3 {q3Label}°C</span>
        </div>
        <div className="forecast-legend-note">
          Day quartiles: Q1 {q1Label}°C, Q3 {q3Label}°C from LST_Day_final · Gauge range: 15°C to 30°C
        </div>
      </div>
    </section>
  );
};

const RouteLink = ({ path, label, activePath, navigate }) => (
  <a
    href={path}
    className={activePath === path ? 'active' : ''}
    aria-current={activePath === path ? 'page' : undefined}
    onClick={(event) => {
      event.preventDefault();
      navigate(path);
    }}
  >
    {label}
  </a>
);

const PageHero = ({ kicker, title, subtitle, tip }) => (
  <section className="panel page-hero">
    <SectionHeader kicker={kicker} title={title} subtitle={subtitle} tip={tip} />
  </section>
);

const SystemStatusCard = ({ status, score, reasons, confidence }) => {
  const statusColors = {
    NORMAL: { bg: 'rgba(75, 192, 75, 0.12)', border: '#4bc04b', text: '#2d7a2d', badge: '✓' },
    CAUTION: { bg: 'rgba(255, 193, 7, 0.12)', border: '#ffc107', text: '#9b7d0f', badge: '⚠' },
    CRITICAL: { bg: 'rgba(235, 87, 87, 0.12)', border: '#eb5757', text: '#a33636', badge: '✕' },
  };
  const colors = statusColors[status] || statusColors.NORMAL;

  return (
    <section className="panel system-status-card">
      <div className="system-status-header">
        <div className="system-status-badge" style={{ background: colors.bg, borderColor: colors.border, color: colors.text }}>
          <span className="system-status-icon">{colors.badge}</span>
          <span className="system-status-label">{status}</span>
        </div>
        <div className="system-status-score">Score: {score}/100</div>
      </div>

      {reasons && reasons.length > 0 && (
        <div className="system-status-reasons">
          <div className="system-status-reasons-title">Observations:</div>
          <ul className="system-status-reasons-list">
            {reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        </div>
      )}

      {!reasons || reasons.length === 0 ? <div className="system-status-all-clear">All systems operating within normal parameters.</div> : null}

      <div className="system-status-confidence">Confidence: {confidence}%</div>
    </section>
  );
};

const TimeSeriesChart = ({ data, distribution }) => {
  if (!data || data.length === 0) {
    return (
      <section className="panel">
        <div className="chart-placeholder">No data available for the 7-day chart.</div>
      </section>
    );
  }

  const q1 = distribution?.day?.q1 || 0;
  const q3 = distribution?.day?.q3 || 0;
  const min = Math.min(...data.filter((d) => d.lst_day != null).map((d) => d.lst_day));
  const max = Math.max(...data.filter((d) => d.lst_day != null).map((d) => d.lst_day));

  const yMin = Math.floor(min - 1);
  const yMax = Math.ceil(max + 1);
  const yRange = yMax - yMin;
  const chartHeight = 200;

  const getY = (temp) => chartHeight - ((temp - yMin) / yRange) * chartHeight;

  // Build SVG path for temperature line
  const observedPoints = data.filter((d) => d.lst_day != null && d.is_observed);
  const interpolatedPoints = data.filter((d) => d.lst_day != null && !d.is_observed);

  const buildPath = (points) => {
    if (points.length === 0) return '';
    const spacing = 400 / (data.length - 1 || 1);
    return points
      .map((point) => {
        const x = data.indexOf(point) * spacing;
        const y = getY(point.lst_day);
        return `${x},${y}`;
      })
      .join(' L ');
  };

  const obsPath = buildPath(observedPoints);
  const interpPath = buildPath(interpolatedPoints);

  // Generate grid lines every 0.5°C
  const gridStep = 0.5;
  const gridLines = [];
  for (let temp = Math.ceil(yMin * 2) / 2; temp <= yMax; temp += gridStep) {
    gridLines.push(temp);
  }

  return (
    <section className="panel">
      <SectionHeader 
        kicker="Trend" 
        title="Historical 7-Day Temperature (Past Week)" 
        subtitle="Solid blue = observed data, dotted gray = interpolated. Dashed lines show Q1 (normal low) and Q3 (normal high) thresholds from historical distribution."
      />

      <div className="chart-container">
        <svg viewBox="0 0 380 220" className="time-series-svg">
          {/* Grid lines for every 0.5°C */}
          {gridLines.map((temp) => {
            const yPos = 10 + getY(temp);
            return (
              <line key={`grid-${temp}`} x1="40" y1={yPos} x2="440" y2={yPos} stroke="rgba(36, 49, 64, 0.08)" strokeWidth="1" />
            );
          })}

          {/* Axes */}
          <line x1="40" y1="10" x2="40" y2={10 + chartHeight} stroke="rgba(36, 49, 64, 0.2)" strokeWidth="1.5" />
          <line x1="40" y1={10 + chartHeight} x2="440" y2={10 + chartHeight} stroke="rgba(36, 49, 64, 0.2)" strokeWidth="1.5" />

          {/* Q1 threshold line (dashed) */}
          <line 
            x1="40" 
            y1={10 + getY(q1)} 
            x2="440" 
            y2={10 + getY(q1)} 
            stroke="#bdbdbd" 
            strokeWidth="1.5" 
            strokeDasharray="4,3" 
            opacity="0.6"
          />

          {/* Q3 threshold line (dashed) */}
          <line 
            x1="40" 
            y1={10 + getY(q3)} 
            x2="440" 
            y2={10 + getY(q3)} 
            stroke="#bdbdbd" 
            strokeWidth="1.5" 
            strokeDasharray="4,3" 
            opacity="0.6"
          />

          {/* Y-axis labels every 1°C */}
          {[yMax, (yMin + yMax) / 2, yMin].map((temp, idx) => (
            <text 
              key={`label-${idx}`}
              x="35" 
              y={15 + getY(temp)} 
              fontSize="11" 
              textAnchor="end" 
              fill="rgba(36, 49, 64, 0.7)"
              fontWeight="500"
            >
              {formatNumber(temp, 1)}°
            </text>
          ))}

          {/* Q1/Q3 value labels on the right */}
          <text 
            x="445" 
            y={12 + getY(q3)} 
            fontSize="9" 
            textAnchor="start" 
            fill="rgba(189, 189, 189, 0.8)"
            fontWeight="600"
          >
            Q3 {formatNumber(q3, 1)}°
          </text>
          <text 
            x="445" 
            y={12 + getY(q1)} 
            fontSize="9" 
            textAnchor="start" 
            fill="rgba(189, 189, 189, 0.8)"
            fontWeight="600"
          >
            Q1 {formatNumber(q1, 1)}°
          </text>

          {/* Observed data line (solid) */}
          {obsPath && <polyline points={obsPath} fill="none" stroke="#2f80ed" strokeWidth="2.5" vectorEffect="non-scaling-stroke" style={{ transform: 'translate(40px, 10px)' }} />}

          {/* Interpolated data line (dotted) */}
          {interpPath && (
            <polyline points={interpPath} fill="none" stroke="#bdbdbd" strokeWidth="2.5" strokeDasharray="5,5" vectorEffect="non-scaling-stroke" style={{ transform: 'translate(40px, 10px)' }} />
          )}

          {/* Data points */}
          {data.map((point, idx) => {
            if (point.lst_day == null) return null;
            const x = (idx * 400) / (data.length - 1 || 1) + 40;
            const y = getY(point.lst_day) + 10;
            const isObs = point.is_observed;
            return (
              <circle
                key={idx}
                cx={x}
                cy={y}
                r="3"
                fill={isObs ? '#2f80ed' : '#bdbdbd'}
                stroke="#fff"
                strokeWidth="1"
                style={{ cursor: 'pointer' }}
              />
            );
          })}
        </svg>
      </div>

      <div className="chart-legend">
        <span className="chart-legend-item">
          <span className="chart-legend-line" style={{ borderColor: '#2f80ed', borderStyle: 'solid', borderWidth: '2px' }} />
          Observed
        </span>
        <span className="chart-legend-item">
          <span className="chart-legend-line" style={{ borderColor: '#bdbdbd', borderStyle: 'dashed', borderWidth: '2px' }} />
          Interpolated
        </span>
        <span className="chart-legend-item">
          <span className="chart-legend-line" style={{ borderColor: '#bdbdbd', borderStyle: 'dashed', borderWidth: '1.5px', opacity: '0.6' }} />
          Q1 (Normal Low) & Q3 (Normal High)
        </span>
      </div>
    </section>
  );
};

const OverviewPage = ({ dashboard, history, status }) => {
  const { dataset, eda, preprocessing, anomalies, realtime, system_status, realtime_history_7days } = dashboard;
  const latestHistoryPoint = history.points.at(-1);

  const infoRows = [
    { label: 'Period', value: `${formatDate(dataset.period.raw_start)} → ${formatDate(dataset.period.raw_end)}`, sub: `Latest available ${formatDate(dataset.period.latest_available)}`, tip: 'Coverage of the dataset currently stored in the database.' },
    { label: 'Location', value: dataset.location.name, sub: `${dataset.location.latitude}, ${dataset.location.longitude}`, tip: 'Point location used to sample the MODIS pixel.' },
    { label: 'Records', value: `${formatNumber(dataset.raw_records, 0)} raw`, sub: `${formatNumber(dataset.processed_records, 0)} processed`, tip: 'Raw AppEEARS extraction versus processed modelling dataset.' },
    { label: 'Ready rows', value: `${formatNumber(preprocessing.train_ready_rows, 0)}`, sub: `${preprocessing.observed_rows} observed · ${preprocessing.non_observed_rows} interpolated`, tip: 'Rows with all required features and targets after preprocessing.' },
  ];

  const edaRows = [
    { label: 'Raw records', value: formatNumber(eda.raw_records, 0), sub: `${formatDate(eda.raw_date_min)} → ${formatDate(eda.raw_date_max)}`, tip: 'Total number of observations in the raw extraction.' },
    { label: 'Observed', value: formatNumber(eda.observed_rows, 0), sub: 'Used for anomaly detection and operational evaluation', tip: 'Rows derived from actual observed values.' },
    { label: 'Interpolated', value: formatNumber(eda.interpolated_rows, 0), sub: 'Filled gaps for modelling continuity', tip: 'Rows estimated to keep the daily time series continuous.' },
    { label: 'Missing Day', value: formatNumber(eda.raw_missing_day_values, 0), sub: 'Before preprocessing', tip: 'Null or zero day-time raw values before cleaning.' },
    { label: 'Missing Night', value: formatNumber(eda.raw_missing_night_values, 0), sub: 'Before preprocessing', tip: 'Null or zero night-time raw values before cleaning.' },
  ];

  const focusAreas = [
    ['EDA', 'Historical patterns and source mix'],
    ['Preprocessing', 'Causal rolling windows and lag features'],
    ['Modeling', 'H+1, H+3, H+7 forecast quality'],
    ['Realtime', 'Latest database row and next-step estimates'],
  ];

  const historyData = realtime_history_7days?.records || [];
  const dataSourceLabel = realtime.is_observed ? '(O) Observed' : '(I) Interpolated';

  return (
    <div className="page-stack">
      <PageHero
        kicker="Overview"
        title={`${dataset.title} dashboard`}
        subtitle="A route-based operational summary for Kamojang LST monitoring. Use the tabs above to move between overview, data analysis, model quality, realtime prediction, and source provenance."
        tip="This page summarizes the whole system at a glance instead of using one long scroll view."
      />

      {system_status && <SystemStatusCard status={system_status.status} score={system_status.status_score} reasons={system_status.reasons} confidence={system_status.confidence} />}

      <TimeSeriesChart data={historyData} distribution={dashboard.eda_distribution} />

      <div className="grid grid-2">
        <section className="panel">
          <SectionHeader kicker="Dataset" title="Project Snapshot" tip="Quick facts about the data source and row counts." />
          <div className="stack">
            {infoRows.map((row) => <MetricCard key={row.label} {...row} />)}
          </div>
        </section>

        <section className="panel">
          <SectionHeader kicker="EDA" title="Historical Summary" tip="Explains the scale and composition of the dataset." />
          <div className="stack">
            {edaRows.map((row) => <MetricCard key={row.label} {...row} />)}
          </div>
        </section>
      </div>

      <div className="grid grid-2">
        <section className="panel">
          <SectionHeader kicker="Focus Areas" title="Workflow" tip="The dashboard is organized around these operational themes." />
          <div className="focus-list">
            {focusAreas.map(([name, note]) => (
              <div key={name} className="focus-item">
                <div>
                  <div className="focus-name">{name}</div>
                  <div className="focus-note">{note}</div>
                </div>
                <div className="pill">Live</div>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <SectionHeader kicker="Status" title="Current system state" tip="A compact operational view of the current database snapshot and forecast readiness." />
          <div className="stack">
            <MetricCard label="Latest row" value={formatDate(realtime.latest_available)} sub={dataSourceLabel} tip="Most recent row available in the database." />
            <MetricCard label="Observed rows" value={formatNumber(eda.observed_rows, 0)} sub="Used for quality control and anomaly detection" tip="Rows derived from actual observed values." />
            {latestHistoryPoint ? <MetricCard label="Latest point" value={`${formatDate(latestHistoryPoint.date)} · ${formatNumber(latestHistoryPoint.day, 1)}°C`} sub={`${formatNumber(latestHistoryPoint.night, 1)}°C night · DTD ${formatNumber(latestHistoryPoint.dtd, 1)}°C`} tip="Latest sample used as the input reference for the realtime forecast." /> : null}
          </div>
        </section>
      </div>
    </div>
  );
};

const EDAPage = ({ dashboard }) => {
  const notebook = dashboard.eda_notebook || {};

  return (
    <div className="page-stack">
      <PageHero
        kicker="Exploratory Data Analysis"
        title="Data analysis"
        subtitle="Monthly valid observations, month-wise LST Day box plots, day and night frequency distributions, cloud coverage, and a scrollable DTD scatter with mean and 2σ thresholds."
        tip="This page is chart-heavy so the distribution structure stays easy to read."
      />

      <div className="grid grid-2 eda-grid">
        <MonthlyValidChart notebook={notebook} />
        <CloudHeatmap cloudMap={notebook.cloud_map} />
      </div>

      <div className="grid grid-2 eda-grid">
        <MonthlyBoxplotChart notebook={notebook} />
        <DistributionChart distribution={notebook.distribution} />
      </div>

      <section className="panel">
        <SectionHeader
          kicker="DTD"
          title="Day-Night temperature difference scatter"
          subtitle="Horizontal scrolling is enabled so the long time span stays readable, and outliers are highlighted against the mean and ±2σ bands."
          tip="The DTD chart is wider than the viewport on purpose so the year labels and anomaly markers remain legible."
        />
        <div className="panel-body">
          <DtdScatterChart dtdScatter={notebook.dtd_scatter} />
        </div>
      </section>
    </div>
  );
};

const ModelQualityPage = ({ dashboard }) => (
  <div className="page-stack">
    <PageHero
      kicker="Model Quality"
      title="Explainable AI Dashboard"
      subtitle="View accuracy %, model consensus, and operational details including feature importance and fuzzy rules for RF and EFS models."
      tip="This page explains model decisions with business metrics (accuracy %) and technical details (features, rules) to support confidence in operational deployment."
    />
    <ModelComparison modeling={dashboard.modeling} distribution={dashboard.eda_distribution} />
  </div>
);

const RealtimePage = ({ dashboard }) => (
  <div className="page-stack">
    <PageHero
      kicker="Realtime"
      title="Latest database forecast"
      subtitle="Use the latest feature snapshot to compare H+1, H+3, and H+7 forecasts from Random Forest and EFS at the same time."
      tip="The page is isolated so the user can focus on the current operational forecast without EDA or provenance clutter."
    />
    <RealtimeComparison realtime={dashboard.realtime} distribution={dashboard.eda_distribution} />
  </div>
);

const SourcesPage = ({ dashboard }) => {
  const { dataset, preprocessing, anomalies, eda } = dashboard;

  return (
    <div className="page-stack">
      <PageHero
        kicker="Sources"
        title="Dataset provenance and quality control"
        subtitle="Trace where the data comes from, how it is preprocessed, and how observed-only anomalies are counted."
        tip="This page separates provenance and cleaning details from the analytical views so the tabs behave like separate pages."
      />

      <div className="grid grid-2">
        <section className="panel">
          <SectionHeader kicker="Dataset Description" title="What the data represents" tip="Summarizes the dataset role, target horizons, and coordinate anchor." />
          <div className="panel-body">
            <div className="copy-block">{dataset.description}</div>
            <ul className="bullet-list">
              <li><strong>Product:</strong> {dataset.product}</li>
              <li><strong>Forecast targets:</strong> {dataset.target_horizons.join(', ')}</li>
              <li><strong>Training rows:</strong> {formatNumber(preprocessing.train_ready_rows, 0)} rows ready for modelling</li>
              <li><strong>Coordinate anchor:</strong> {dataset.location.latitude}, {dataset.location.longitude}</li>
            </ul>
          </div>
        </section>

        <section className="panel">
          <SectionHeader kicker="Sources" title="Files and provenance" tip="Source files used to build the database and the processed training dataset." />
          <div className="panel-body sources-list">
            {dataset.sources.map((source) => (
              <div key={source} className="source-chip-card" title={`Source file: ${source}`}>
                <div>
                  <div className="source-name">{source.split('/').pop()}</div>
                  <div className="source-path">{source}</div>
                </div>
                <div className="source-tag">source</div>
              </div>
            ))}
          </div>
        </section>
      </div>

      <section className="panel">
        <SectionHeader kicker="Quality Control" title="Observed-only anomaly detection" tip="Isolation Forest and Local Outlier Factor are applied only to observed rows to avoid false positives on interpolated values." />
        <div className="panel-body anomaly-grid">
          <MetricCard label="Isolation Forest" value={formatNumber(anomalies.if_anomalies, 0)} sub={`${formatNumber(anomalies.if_rate, 1)}% of observed rows`} tip="Anomalies detected by Isolation Forest." />
          <MetricCard label="Local Outlier Factor" value={formatNumber(anomalies.lof_anomalies, 0)} sub={`${formatNumber(anomalies.lof_rate, 1)}% of observed rows`} tip="Anomalies detected by Local Outlier Factor." />
          <MetricCard label="High confidence" value={formatNumber(anomalies.high_confidence_anomalies, 0)} sub="IF + LOF agree on the same day" tip="Days flagged by both anomaly detectors." />
          <MetricCard label="Agreement rate" value={`${formatNumber(anomalies.high_confidence_rate, 1)}%`} sub="Conservative anomaly signal" tip="Share of observed rows flagged by both detectors." />
        </div>
      </section>

      <section className="panel">
        <SectionHeader kicker="EDA Reference" title="Quick source mix reminder" tip="Useful when checking how many days were observed versus interpolated in the historical record." />
        <div className="panel-body">
          <div className="chip-row">
            <InfoChip label="Observed" value={formatNumber(eda.observed_rows, 0)} tip="Rows derived from actual observed values." />
            <InfoChip label="Interpolated" value={formatNumber(eda.interpolated_rows, 0)} tip="Rows estimated to keep the daily time series continuous." />
            <InfoChip label="Missing Day" value={formatNumber(eda.raw_missing_day_values, 0)} tip="Null or zero day-time raw values before cleaning." />
            <InfoChip label="Missing Night" value={formatNumber(eda.raw_missing_night_values, 0)} tip="Null or zero night-time raw values before cleaning." />
          </div>
        </div>
      </section>
    </div>
  );
};

const LoadingState = ({ error, status }) => (
  <div className="loading-screen">
    <div className="loading-card">
      <div className="loading-title">Kamojang Geothermal Anomaly LST Dashboard</div>
      <div className="loading-copy">{error || status}</div>
    </div>
  </div>
);

function App() {
  const [dashboard, setDashboard] = useState(null);
  const [history, setHistory] = useState(null);
  const [error, setError] = useState('');
  const [status, setStatus] = useState('Connecting to backend...');
  const { route, navigate } = useRouteState();

  useEffect(() => {
    const load = async () => {
      try {
        const [dashboardData, historyData] = await Promise.all([
          api('/api/v1/dashboard/summary'),
          api('/api/v1/timeseries/history?window=150'),
        ]);

        setDashboard(dashboardData);
        setHistory(historyData);
        setStatus(`Connected · Latest data ${formatDate(dashboardData.realtime.latest_available)}`);
      } catch (requestError) {
        console.error(requestError);
        setError('Unable to load dashboard data. Make sure the FastAPI backend is running.');
        setStatus('Backend unavailable');
      }
    };

    load();
  }, []);

  if (!dashboard || !history) {
    return <LoadingState error={error} status={status} />;
  }

  const currentRoute = ROUTES.find((entry) => entry.path === route) || ROUTES[0];
  const { dataset, eda, preprocessing, anomalies, realtime } = dashboard;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">A</div>
          <div>
            <div className="brand-title">Geothermal Dashboard</div>
            <div className="brand-subtitle">Kamojang LST Monitoring</div>
          </div>
        </div>

        <nav className="topnav" aria-label="Primary navigation">
          {ROUTES.map((entry) => (
            <RouteLink key={entry.path} path={entry.path} label={entry.label} activePath={route} navigate={navigate} />
          ))}
        </nav>

        <div className="top-actions">
          <div className="search-box">Search...</div>
          <a className="about-link" href="/sources" onClick={(event) => { event.preventDefault(); navigate('/sources'); }}>About</a>
        </div>
      </header>

      <div className="subbar">
        <div className="subbar-title">LST-Kamojang 2010-2026 · {currentRoute.kicker}</div>
        <div className="subbar-status">{status}</div>
      </div>

      {error ? <div className="error-banner">{error}</div> : null}

      <main className="page-main">
        {route === '/' ? <OverviewPage dashboard={dashboard} history={history} status={status} /> : null}
        {route === '/eda' ? <EDAPage dashboard={dashboard} /> : null}
        {route === '/model-quality' ? <ModelQualityPage dashboard={dashboard} /> : null}
        {route === '/realtime' ? <RealtimePage dashboard={dashboard} /> : null}
        {route === '/sources' ? <SourcesPage dashboard={dashboard} /> : null}
      </main>
    </div>
  );
}

export default App;
