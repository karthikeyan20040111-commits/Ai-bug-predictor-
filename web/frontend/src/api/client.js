/**
 * API Client for AI Bug Predictor
 * 
 * Handles all backend API communications
 */

const API_BASE_URL = 'http://localhost:8000';

class APIClient {
  /**
   * List available datasets
   */
  async listDatasets() {
    const response = await fetch(`${API_BASE_URL}/api/datasets`);
    if (!response.ok) {
      throw new Error('Failed to fetch datasets');
    }
    return response.json();
  }

  /**
   * Run a new experiment
   * @param {string} dataset - Dataset filename
   * @param {string[]} models - Array of model names
   * @param {number} randomSeed - Random seed for reproducibility
   */
  async runExperiment(dataset, models, randomSeed = 42) {
    const response = await fetch(`${API_BASE_URL}/api/run-experiment`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        dataset,
        models,
        random_seed: randomSeed,
      }),
    });

    if (!response.ok) {
      const error = await response.json();
      throw new Error(error.detail || 'Failed to start experiment');
    }

    return response.json();
  }

  /**
   * Get experiment status
   * @param {string} experimentId - Experiment ID
   */
  async getStatus(experimentId) {
    const response = await fetch(`${API_BASE_URL}/api/status/${experimentId}`);
    if (!response.ok) {
      throw new Error('Failed to fetch experiment status');
    }
    return response.json();
  }

  /**
   * Get experiment results
   * @param {string} experimentId - Experiment ID
   */
  async getResults(experimentId) {
    const response = await fetch(`${API_BASE_URL}/api/results/${experimentId}`);
    if (!response.ok) {
      throw new Error('Failed to fetch experiment results');
    }
    return response.json();
  }

  /**
   * List recent experiments
   * @param {number} limit - Number of experiments to return
   */
  async listExperiments(limit = 10) {
    const response = await fetch(`${API_BASE_URL}/api/experiments?limit=${limit}`);
    if (!response.ok) {
      throw new Error('Failed to fetch experiments');
    }
    return response.json();
  }

  /**
   * Get download URL for a file
   * @param {string} experimentId - Experiment ID
   * @param {string} fileType - File type (summary, comparison, report, log)
   */
  getDownloadUrl(experimentId, fileType) {
    return `${API_BASE_URL}/api/download/${experimentId}/${fileType}`;
  }
}

export default new APIClient();
