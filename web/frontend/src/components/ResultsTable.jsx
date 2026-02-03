function ResultsTable({ data }) {
    if (!data || data.length === 0) {
        return <p>No results available</p>;
    }

    // Get all metric columns (exclude model and dataset)
    const metrics = Object.keys(data[0]).filter(
        key => key !== 'model' && key !== 'dataset'
    );

    return (
        <div className="table-container">
            <table className="results-table">
                <thead>
                    <tr>
                        <th>Model</th>
                        {metrics.map(metric => (
                            <th key={metric}>{metric.toUpperCase()}</th>
                        ))}
                    </tr>
                </thead>
                <tbody>
                    {data.map((row, index) => (
                        <tr key={index}>
                            <td className="model-cell">{row.model.toUpperCase()}</td>
                            {metrics.map(metric => (
                                <td key={metric} className="metric-cell">
                                    {typeof row[metric] === 'number'
                                        ? row[metric].toFixed(4)
                                        : row[metric]}
                                </td>
                            ))}
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

export default ResultsTable;
