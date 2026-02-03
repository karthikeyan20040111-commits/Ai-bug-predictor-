import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import apiClient from '../api/client';

function RunExperiment() {
    const navigate = useNavigate();

    const [datasets, setDatasets] = useState([]);
    const [selectedDataset, setSelectedDataset] = useState('');
    const [selectedModels, setSelectedModels] = useState([]);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    const availableModels = [
        { id: 'lr', name: 'Logistic Regression', description: 'Fast baseline with L2 regularization' },
        { id: 'rf', name: 'Random Forest', description: 'Ensemble of decision trees' },
        { id: 'svm', name: 'Support Vector Machine', description: 'RBF kernel classification' },
        { id: 'mlp', name: 'Neural Network', description: 'Multi-layer perceptron (requires PyTorch)' },
    ];

    useEffect(() => {
        loadDatasets();
    }, []);

    const loadDatasets = async () => {
        try {
            const data = await apiClient.listDatasets();
            setDatasets(data.datasets || []);
            if (data.datasets && data.datasets.length > 0) {
                setSelectedDataset(data.datasets[0]);
            }
        } catch (err) {
            setError('Failed to load datasets. Make sure the backend server is running.');
            console.error(err);
        }
    };

    const toggleModel = (modelId) => {
        if (selectedModels.includes(modelId)) {
            setSelectedModels(selectedModels.filter(m => m !== modelId));
        } else {
            setSelectedModels([...selectedModels, modelId]);
        }
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        setError(null);

        if (!selectedDataset) {
            setError('Please select a dataset');
            return;
        }

        if (selectedModels.length === 0) {
            setError('Please select at least one model');
            return;
        }

        setLoading(true);

        try {
            const response = await apiClient.runExperiment(selectedDataset, selectedModels);
            navigate(`/results/${response.experiment_id}`);
        } catch (err) {
            setError(err.message);
            setLoading(false);
        }
    };

    return (
        <div className="container page">
            <div className="page-header">
                <h1>Run New Experiment</h1>
                <p>Configure and execute a defect prediction experiment</p>
            </div>

            <form onSubmit={handleSubmit} className="experiment-form">
                <div className="form-section">
                    <label className="form-label">
                        Dataset
                        <select
                            value={selectedDataset}
                            onChange={(e) => setSelectedDataset(e.target.value)}
                            className="form-select"
                            disabled={loading}
                        >
                            {datasets.length === 0 && <option>Loading...</option>}
                            {datasets.map(dataset => (
                                <option key={dataset} value={dataset}>{dataset}</option>
                            ))}
                        </select>
                    </label>

                    {datasets.length === 0 && !error && (
                        <p className="help-text">
                            No datasets found. Add CSV files to <code>data/raw/</code>
                        </p>
                    )}
                </div>

                <div className="form-section">
                    <label className="form-label">Select Models</label>
                    <div className="models-grid">
                        {availableModels.map(model => (
                            <div
                                key={model.id}
                                className={`model-card ${selectedModels.includes(model.id) ? 'selected' : ''}`}
                                onClick={() => !loading && toggleModel(model.id)}
                            >
                                <div className="model-checkbox">
                                    <input
                                        type="checkbox"
                                        checked={selectedModels.includes(model.id)}
                                        onChange={() => toggleModel(model.id)}
                                        disabled={loading}
                                    />
                                </div>
                                <div className="model-info">
                                    <h4>{model.name}</h4>
                                    <p>{model.description}</p>
                                </div>
                            </div>
                        ))}
                    </div>
                </div>

                {error && (
                    <div className="alert alert-error">
                        {error}
                    </div>
                )}

                <div className="form-actions">
                    <button
                        type="submit"
                        className="btn btn-primary btn-large"
                        disabled={loading || !selectedDataset || selectedModels.length === 0}
                    >
                        {loading ? (
                            <>
                                <span className="spinner"></span>
                                Running Experiment...
                            </>
                        ) : (
                            'Run Experiment'
                        )}
                    </button>
                </div>

                {loading && (
                    <div className="info-box">
                        <p>
                            <strong>Experiment is running in the background...</strong>
                        </p>
                        <p>This may take a few minutes depending on dataset size and number of models.</p>
                    </div>
                )}
            </form>
        </div>
    );
}

export default RunExperiment;
