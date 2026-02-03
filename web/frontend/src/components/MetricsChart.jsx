import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
} from 'recharts';

function MetricsChart({ data }) {
    if (!data || data.length === 0) {
        return <p>No data available for chart</p>;
    }

    // Transform data for recharts
    const chartData = data.map(row => ({
        model: row.model.toUpperCase(),
        Accuracy: row.accuracy || 0,
        F1: row.f1 || 0,
        Precision: row.precision || 0,
        Recall: row.recall || 0,
    }));

    return (
        <div className="chart-container">
            <ResponsiveContainer width="100%" height={400}>
                <BarChart data={chartData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="model" />
                    <YAxis domain={[0, 1]} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Accuracy" fill="#4CAF50" />
                    <Bar dataKey="F1" fill="#2196F3" />
                    <Bar dataKey="Precision" fill="#FF9800" />
                    <Bar dataKey="Recall" fill="#9C27B0" />
                </BarChart>
            </ResponsiveContainer>
        </div>
    );
}

export default MetricsChart;
