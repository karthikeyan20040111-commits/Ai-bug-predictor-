import { Link } from 'react-router-dom';
import { useEffect, useState } from 'react';
import apiClient from '../api/client';

function Home() {
    const [recentExperiments, setRecentExperiments] = useState([]);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        loadRecentExperiments();
    }, []);

    const loadRecentExperiments = async () => {
        try {
            const data = await apiClient.listExperiments(5);
            setRecentExperiments(data.experiments || []);
        } catch (error) {
            console.error('Error loading experiments:', error);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="container page">
            <div className="hero">
                <h1 className="hero-title">🐛 AI Bug Predictor</h1>
                <p className="hero-subtitle">
                    Research-oriented AI system for predicting bug-prone source code modules
                </p>
                <Link to="/run-experiment" className="btn btn-primary btn-large">
                    Run New Experiment
                </Link>
            </div>

            <div className="features">
                <div className="feature-card">
                    <div className="feature-icon">🤖</div>
                    <h3>Machine Learning</h3>
                    <p>Train models on real-world defect datasets</p>
                </div>

                <div className="feature-card">
                    <div className="feature-icon">📊</div>
                    <h3>Comprehensive Metrics</h3>
                    <p>Accuracy, Precision, Recall, F1, ROC-AUC</p>
                </div>

                <div className="feature-card">
                    <div className="feature-icon">⚖️</div>
                    <h3>Imbalance Handling</h3>
                    <p>SMOTE, class weights, stratified sampling</p>
                </div>
            </div>

            {!loading && recentExperiments.length > 0 && (
                <div className="recent-experiments">
                    <h2>Recent Experiments</h2>
                    <div className="experiments-list">
                        {recentExperiments.map((exp) => (
                            <Link
                                key={exp.id}
                                to={`/results/${exp.id}`}
                                className="experiment-item"
                            >
                                <div className="experiment-header">
                                    <span className="experiment-id">{exp.id}</span>
                                    <span className={`status-badge status-${exp.status}`}>
                                        {exp.status}
                                    </span>
                                </div>
                                <div className="experiment-details">
                                    <span>Dataset: {exp.dataset}</span>
                                    <span>Models: {exp.models.join(', ')}</span>
                                </div>
                                <div className="experiment-date">
                                    {new Date(exp.created_at).toLocaleString()}
                                </div>
                            </Link>
                        ))}
                    </div>
                </div>
            )}

            <div className="info-section">
                <h2>About</h2>
                <p>
                    This system uses machine learning to predict which software modules
                    are likely to contain bugs before compilation. It supports multiple ML
                    algorithms including Logistic Regression, Random Forest, SVM, and
                    Neural Networks.
                </p>
                <p>
                    Built for research purposes using industry-standard datasets
                    (PROMISE, NASA MDP).
                </p>
            </div>
        </div>
    );
}

export default Home;
