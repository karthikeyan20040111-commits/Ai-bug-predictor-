import { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import apiClient from '../api/client';
import ResultsTable from '../components/ResultsTable';
import MetricsChart from '../components/MetricsChart';

function Results() {
    const { experimentId } = useParams();
    const [status, setStatus] = useState(null);
    const [results, setResults] = useState(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        loadExperiment();
        const interval = setInterval(checkStatus, 3000); // Poll every 3 seconds

        return () => clearInterval(interval);
    }, [experimentId]);

    const loadExperiment = async () => {
        try {
            const statusData = await apiClient.getStatus(experimentId);
            setStatus(statusData);

            if (statusData.status === 'completed') {
                const resultsData = await apiClient.getResults(experimentId);
                setResults(resultsData);
            }

            setLoading(false);
        } catch (err) {
            setError(err.message);
            setLoading(false);
        }
    };

    const checkStatus = async () => {
        try {
            const statusData = await apiClient.getStatus(experimentId);
            setStatus(statusData);

            if (statusData.status === 'completed' && !results) {
                const resultsData = await apiClient.getResults(experimentId);
                setResults(resultsData);
            }
        } catch (err) {
            console.error('Error checking status:', err);
        }
    };

    const downloadFile = (fileType) => {
        const url = apiClient.getDownloadUrl(experimentId, fileType);
        window.open(url, '_blank');
    };

    if (loading) {
        return (
            <div className="container page">
                <div className="loading-state">
                    <div className="spinner-large"></div>
                    <p>Loading experiment...</p>
                </div>
            </div>
        );
    }

    if (error) {
        return (
            <div className="container page">
                <div className="alert alert-error">
                    Error: {error}
                </div>
                <Link to="/" className="btn btn-secondary">Back to Home</Link>
            </div>
        );
    }

    return (
        <div className="container page">
            <div className="page-header">
                <div>
                    <h1>Experiment Results</h1>
                    <p className="experiment-id">ID: {experimentId}</p>
                </div>
                <span className={`status-badge status-${status.status} large`}>
                    {status.status}
                </span>
            </div>

            <div className="experiment-metadata">
                <div className="metadata-item">
                    <strong>Dataset:</strong> {status.dataset}
                </div>
                <div className="metadata-item">
                    <strong>Models:</strong> {status.models.join(', ')}
                </div>
                <div className="metadata-item">
                    <strong>Created:</strong> {new Date(status.created_at).toLocaleString()}
                </div>
                {status.completed_at && (
                    <div className="metadata-item">
                        <strong>Completed:</strong> {new Date(status.completed_at).toLocaleString()}
                    </div>
                )}
            </div>

            {status.status === 'running' && (
                <div className="info-box">
                    <div className="spinner"></div>
                    <p><strong>Experiment is running...</strong></p>
                    <p>This page will auto-update when results are available.</p>
                </div>
            )}

            {status.status === 'failed' && (
                <div className="alert alert-error">
                    <strong>Experiment Failed</strong>
                    <p>{status.error}</p>
                </div>
            )}

            {status.status === 'completed' && results && (
                <>
                    {results.best_model && (
                        <div className="best-model-card">
                            <h3>🏆 Best Model</h3>
                            <div className="best-model-content">
                                <div className="model-name">{results.best_model.name.toUpperCase()}</div>
                                <div className="model-metrics">
                                    <div className="metric">
                                        <span className="metric-label">F1 Score</span>
                                        <span className="metric-value">{results.best_model.f1.toFixed(4)}</span>
                                    </div>
                                    {results.best_model.accuracy && (
                                        <div className="metric">
                                            <span className="metric-label">Accuracy</span>
                                            <span className="metric-value">{results.best_model.accuracy.toFixed(4)}</span>
                                        </div>
                                    )}
                                </div>
                            </div>
                        </div>
                    )}

                    {results.summary && (
                        <div className="results-section">
                            <h2>Performance Metrics</h2>
                            <ResultsTable data={results.summary} />
                        </div>
                    )}

                    {results.summary && (
                        <div className="results-section">
                            <h2>Model Comparison</h2>
                            <MetricsChart data={results.summary} />
                        </div>
                    )}

                    <div className="results-section">
                        <h2>Download Results</h2>
                        <div className="download-buttons">
                            {results.files?.summary && (
                                <button
                                    onClick={() => downloadFile('summary')}
                                    className="btn btn-secondary"
                                >
                                    📄 Summary CSV
                                </button>
                            )}
                            {results.files?.comparison && (
                                <button
                                    onClick={() => downloadFile('comparison')}
                                    className="btn btn-secondary"
                                >
                                    📊 Full Comparison
                                </button>
                            )}
                            {results.files?.report && (
                                <button
                                    onClick={() => downloadFile('report')}
                                    className="btn btn-secondary"
                                >
                                    📝 Text Report
                                </button>
                            )}
                            {results.files?.log && (
                                <button
                                    onClick={() => downloadFile('log')}
                                    className="btn btn-secondary"
                                >
                                    🗒️ Execution Log
                                </button>
                            )}
                            {(!results.files?.summary && !results.files?.comparison &&
                                !results.files?.report && !results.files?.log) && (
                                    <p className="text-muted">No result files available for this experiment.</p>
                                )}
                        </div>
                    </div>
                </>
            )}

            <div className="page-actions">
                <Link to="/run-experiment" className="btn btn-primary">
                    Run Another Experiment
                </Link>
                <Link to="/" className="btn btn-secondary">
                    Back to Home
                </Link>
            </div>
        </div>
    );
}

export default Results;
