// Training data extracted from Scikit-Learn splits (random_state=42, stratify=y)
// 120 samples of features: [sepal_length, sepal_width, petal_length, petal_width]
const trainingData = [
    {"features": [4.4, 2.9, 1.4, 0.2], "species": "setosa"},
    {"features": [4.9, 2.5, 4.5, 1.7], "species": "virginica"},
    {"features": [6.8, 2.8, 4.8, 1.4], "species": "versicolor"},
    {"features": [4.9, 3.1, 1.5, 0.1], "species": "setosa"},
    {"features": [5.5, 2.5, 4.0, 1.3], "species": "versicolor"},
    {"features": [6.3, 2.5, 5.0, 1.9], "species": "virginica"},
    {"features": [5.6, 2.7, 4.2, 1.3], "species": "versicolor"},
    {"features": [6.3, 2.8, 5.1, 1.5], "species": "virginica"},
    {"features": [7.7, 3.0, 6.1, 2.3], "species": "virginica"},
    {"features": [7.7, 3.8, 6.7, 2.2], "species": "virginica"},
    {"features": [7.6, 3.0, 6.6, 2.1], "species": "virginica"},
    {"features": [6.0, 2.9, 4.5, 1.5], "species": "versicolor"},
    {"features": [5.0, 2.0, 3.5, 1.0], "species": "versicolor"},
    {"features": [5.8, 2.7, 4.1, 1.0], "species": "versicolor"},
    {"features": [5.8, 2.6, 4.0, 1.2], "species": "versicolor"},
    {"features": [4.7, 3.2, 1.6, 0.2], "species": "setosa"},
    {"features": [5.1, 3.8, 1.5, 0.3], "species": "setosa"},
    {"features": [6.7, 2.5, 5.8, 1.8], "species": "virginica"},
    {"features": [6.4, 3.1, 5.5, 1.8], "species": "virginica"},
    {"features": [5.4, 3.4, 1.5, 0.4], "species": "setosa"},
    {"features": [6.3, 2.5, 4.9, 1.5], "species": "versicolor"},
    {"features": [5.1, 3.8, 1.6, 0.2], "species": "setosa"},
    {"features": [7.9, 3.8, 6.4, 2.0], "species": "virginica"},
    {"features": [5.0, 3.0, 1.6, 0.2], "species": "setosa"},
    {"features": [5.5, 2.4, 3.7, 1.0], "species": "versicolor"},
    {"features": [6.3, 2.9, 5.6, 1.8], "species": "virginica"},
    {"features": [6.4, 2.7, 5.3, 1.9], "species": "virginica"},
    {"features": [5.0, 3.4, 1.6, 0.4], "species": "setosa"},
    {"features": [5.6, 2.8, 4.9, 2.0], "species": "virginica"},
    {"features": [5.0, 3.5, 1.3, 0.3], "species": "setosa"},
    {"features": [5.1, 3.7, 1.5, 0.4], "species": "setosa"},
    {"features": [6.1, 2.8, 4.0, 1.3], "species": "versicolor"},
    {"features": [6.1, 3.0, 4.6, 1.4], "species": "versicolor"},
    {"features": [5.7, 4.4, 1.5, 0.4], "species": "setosa"},
    {"features": [6.9, 3.1, 5.4, 2.1], "species": "virginica"},
    {"features": [6.2, 3.4, 5.4, 2.3], "species": "virginica"},
    {"features": [5.7, 2.6, 3.5, 1.0], "species": "versicolor"},
    {"features": [5.2, 2.7, 3.9, 1.4], "species": "versicolor"},
    {"features": [6.7, 3.3, 5.7, 2.5], "species": "virginica"},
    {"features": [5.9, 3.2, 4.8, 1.8], "species": "versicolor"},
    {"features": [4.6, 3.4, 1.4, 0.3], "species": "setosa"},
    {"features": [7.0, 3.2, 4.7, 1.4], "species": "versicolor"},
    {"features": [5.4, 3.9, 1.3, 0.4], "species": "setosa"},
    {"features": [7.4, 2.8, 6.1, 1.9], "species": "virginica"},
    {"features": [4.9, 3.0, 1.4, 0.2], "species": "setosa"},
    {"features": [5.1, 3.5, 1.4, 0.3], "species": "setosa"},
    {"features": [5.8, 2.7, 5.1, 1.9], "species": "virginica"},
    {"features": [5.0, 3.2, 1.2, 0.2], "species": "setosa"},
    {"features": [4.5, 2.3, 1.3, 0.3], "species": "setosa"},
    {"features": [4.8, 3.0, 1.4, 0.1], "species": "setosa"},
    {"features": [4.8, 3.0, 1.4, 0.3], "species": "setosa"},
    {"features": [5.6, 2.9, 3.6, 1.3], "species": "versicolor"},
    {"features": [6.3, 3.3, 6.0, 2.5], "species": "virginica"},
    {"features": [5.7, 2.8, 4.5, 1.3], "species": "versicolor"},
    {"features": [5.1, 3.5, 1.4, 0.2], "species": "setosa"},
    {"features": [5.9, 3.0, 5.1, 1.8], "species": "virginica"},
    {"features": [5.7, 2.8, 4.1, 1.3], "species": "versicolor"},
    {"features": [6.3, 3.4, 5.6, 2.4], "species": "virginica"},
    {"features": [4.6, 3.2, 1.4, 0.2], "species": "setosa"},
    {"features": [5.8, 2.7, 5.1, 1.9], "species": "virginica"},
    {"features": [5.5, 3.5, 1.3, 0.2], "species": "setosa"},
    {"features": [5.5, 2.3, 4.0, 1.3], "species": "versicolor"},
    {"features": [5.7, 2.5, 5.0, 2.0], "species": "virginica"},
    {"features": [4.8, 3.4, 1.9, 0.2], "species": "setosa"},
    {"features": [6.0, 2.7, 5.1, 1.6], "species": "versicolor"},
    {"features": [5.5, 2.6, 4.4, 1.2], "species": "versicolor"},
    {"features": [7.7, 2.8, 6.7, 2.0], "species": "virginica"},
    {"features": [5.6, 3.0, 4.5, 1.5], "species": "versicolor"},
    {"features": [6.5, 2.8, 4.6, 1.5], "species": "versicolor"},
    {"features": [6.4, 3.2, 5.3, 2.3], "species": "virginica"},
    {"features": [5.1, 3.4, 1.5, 0.2], "species": "setosa"},
    {"features": [5.1, 3.3, 1.7, 0.5], "species": "setosa"},
    {"features": [5.0, 3.6, 1.4, 0.2], "species": "setosa"},
    {"features": [6.0, 2.2, 5.0, 1.5], "species": "virginica"},
    {"features": [5.8, 2.7, 3.9, 1.2], "species": "versicolor"},
    {"features": [7.2, 3.0, 5.8, 1.6], "species": "virginica"},
    {"features": [5.5, 2.4, 3.8, 1.1], "species": "versicolor"},
    {"features": [6.7, 3.0, 5.2, 2.3], "species": "virginica"},
    {"features": [6.3, 2.7, 4.9, 1.8], "species": "virginica"},
    {"features": [6.0, 3.4, 4.5, 1.6], "species": "versicolor"},
    {"features": [4.9, 3.1, 1.5, 0.2], "species": "setosa"},
    {"features": [5.8, 2.8, 5.1, 2.4], "species": "virginica"},
    {"features": [6.2, 2.2, 4.5, 1.5], "species": "versicolor"},
    {"features": [5.0, 3.5, 1.6, 0.6], "species": "setosa"},
    {"features": [6.9, 3.2, 5.7, 2.3], "species": "virginica"},
    {"features": [5.2, 4.1, 1.5, 0.1], "species": "setosa"},
    {"features": [7.2, 3.6, 6.1, 2.5], "species": "virginica"},
    {"features": [5.1, 2.5, 3.0, 1.1], "species": "versicolor"},
    {"features": [6.7, 3.1, 4.7, 1.5], "species": "versicolor"},
    {"features": [4.8, 3.1, 1.6, 0.2], "species": "setosa"},
    {"features": [6.2, 2.9, 4.3, 1.3], "species": "versicolor"},
    {"features": [6.5, 3.2, 5.1, 2.0], "species": "virginica"},
    {"features": [5.1, 3.8, 1.9, 0.4], "species": "setosa"},
    {"features": [4.3, 3.0, 1.1, 0.1], "species": "setosa"},
    {"features": [6.7, 3.3, 5.7, 2.1], "species": "virginica"},
    {"features": [7.7, 2.6, 6.9, 2.3], "species": "virginica"},
    {"features": [6.8, 3.0, 5.5, 2.1], "species": "virginica"},
    {"features": [6.3, 2.3, 4.4, 1.3], "species": "versicolor"},
    {"features": [6.2, 2.8, 4.8, 1.8], "species": "virginica"},
    {"features": [5.4, 3.9, 1.7, 0.4], "species": "setosa"},
    {"features": [6.8, 3.2, 5.9, 2.3], "species": "virginica"},
    {"features": [5.7, 2.9, 4.2, 1.3], "species": "versicolor"},
    {"features": [7.2, 3.2, 6.0, 1.8], "species": "virginica"},
    {"features": [7.1, 3.0, 5.9, 2.1], "species": "virginica"},
    {"features": [5.3, 3.7, 1.5, 0.2], "species": "setosa"},
    {"features": [6.4, 2.9, 4.3, 1.3], "species": "versicolor"},
    {"features": [6.1, 2.8, 4.7, 1.2], "species": "versicolor"},
    {"features": [5.7, 3.0, 4.2, 1.2], "species": "versicolor"},
    {"features": [5.6, 3.0, 4.1, 1.3], "species": "versicolor"},
    {"features": [6.7, 3.1, 4.4, 1.4], "species": "versicolor"},
    {"features": [5.2, 3.5, 1.5, 0.2], "species": "setosa"},
    {"features": [6.4, 2.8, 5.6, 2.1], "species": "virginica"},
    {"features": [6.0, 2.2, 4.0, 1.0], "species": "versicolor"},
    {"features": [5.9, 3.0, 4.2, 1.5], "species": "versicolor"},
    {"features": [4.8, 3.4, 1.6, 0.2], "species": "setosa"},
    {"features": [4.9, 3.6, 1.4, 0.1], "species": "setosa"},
    {"features": [4.7, 3.2, 1.3, 0.2], "species": "setosa"},
    {"features": [5.5, 4.2, 1.4, 0.2], "species": "setosa"},
    {"features": [6.9, 3.1, 4.9, 1.5], "species": "versicolor"},
    {"features": [4.6, 3.1, 1.5, 0.2], "species": "setosa"}
];

// Species information dictionary
const speciesInfo = {
    "setosa": {
        name: "Iris Setosa",
        description: "Iris setosa is characterized by small, narrow petals and wide sepals. It is typically found in cooler, wet coastal regions and is the most easily distinguishable class of the three.",
        image: "images/setosa.png",
        theme: "setosa-theme"
    },
    "versicolor": {
        name: "Iris Versicolor",
        description: "Iris versicolor (blue flag) is the intermediate species. Its features lie between Setosa and Virginica, with moderate-sized sepals and petals. It commonly grows in wet meadows and marshy environments.",
        image: "images/versicolor.png",
        theme: "versicolor-theme"
    },
    "virginica": {
        name: "Iris Virginica",
        description: "Iris virginica (Virginia iris) has the largest petals and sepals of the three species. It is highly robust and adapts well to wetland regions. It is closely related to Versicolor but has distinctively larger dimensions.",
        image: "images/virginica.png",
        theme: "virginica-theme"
    }
};

// UI Elements
const sliders = {
    sepalLength: document.getElementById('sepal-length'),
    sepalWidth: document.getElementById('sepal-width'),
    petalLength: document.getElementById('petal-length'),
    petalWidth: document.getElementById('petal-width')
};

const displays = {
    sepalLength: document.getElementById('sepal-length-val'),
    sepalWidth: document.getElementById('sepal-width-val'),
    petalLength: document.getElementById('petal-length-val'),
    petalWidth: document.getElementById('petal-width-val')
};

const predCard = document.getElementById('prediction-card');
const predSpeciesText = document.getElementById('predicted-species');
const speciesImg = document.getElementById('species-image');
const speciesDesc = document.getElementById('species-description');

// Euclidean distance helper
function euclideanDistance(point1, point2) {
    return Math.sqrt(
        Math.pow(point1[0] - point2[0], 2) +
        Math.pow(point1[1] - point2[1], 2) +
        Math.pow(point1[2] - point2[2], 2) +
        Math.pow(point1[3] - point2[3], 2)
    );
}

// KNN Classifier (K=5)
function knnClassify(sepalLength, sepalWidth, petalLength, petalWidth, k = 5) {
    const query = [sepalLength, sepalWidth, petalLength, petalWidth];
    
    // Calculate distances to all training points
    const distances = trainingData.map(sample => {
        return {
            distance: euclideanDistance(query, sample.features),
            species: sample.species
        };
    });
    
    // Sort by distance (ascending)
    distances.sort((a, b) => a.distance - b.distance);
    
    // Get top k neighbors
    const neighbors = distances.slice(0, k);
    
    // Count votes
    const votes = {};
    neighbors.forEach(neighbor => {
        votes[neighbor.species] = (votes[neighbor.species] || 0) + 1;
    });
    
    // Find majority vote
    let bestSpecies = "";
    let maxVotes = -1;
    for (const species in votes) {
        if (votes[species] > maxVotes) {
            maxVotes = votes[species];
            bestSpecies = species;
        }
    }
    
    return bestSpecies;
}

// Update UI on state change
function updatePrediction() {
    const sl = parseFloat(sliders.sepalLength.value);
    const sw = parseFloat(sliders.sepalWidth.value);
    const pl = parseFloat(sliders.petalLength.value);
    const pw = parseFloat(sliders.petalWidth.value);
    
    // Update labels
    displays.sepalLength.textContent = sl.toFixed(1);
    displays.sepalWidth.textContent = sw.toFixed(1);
    displays.petalLength.textContent = pl.toFixed(1);
    displays.petalWidth.textContent = pw.toFixed(1);
    
    // Predict
    const predicted = knnClassify(sl, sw, pl, pw, 5);
    const info = speciesInfo[predicted];
    
    // Update DOM elements with transitions
    predSpeciesText.textContent = info.name;
    speciesDesc.textContent = info.description;
    
    // Handle image fading transition
    if (speciesImg.getAttribute('src') !== info.image) {
        speciesImg.style.opacity = '0';
        setTimeout(() => {
            speciesImg.setAttribute('src', info.image);
            speciesImg.style.opacity = '1';
        }, 300);
    }
    
    // Update theme styling classes on prediction card
    predCard.classList.remove('setosa-theme', 'versicolor-theme', 'virginica-theme');
    predCard.classList.add(info.theme);
}

// Preset Setter
function setPreset(sl, sw, pl, pw) {
    sliders.sepalLength.value = sl;
    sliders.sepalWidth.value = sw;
    sliders.petalLength.value = pl;
    sliders.petalWidth.value = pw;
    updatePrediction();
}

// Event Listeners setup
Object.keys(sliders).forEach(key => {
    sliders[key].addEventListener('input', updatePrediction);
});

// Run prediction on load
window.addEventListener('DOMContentLoaded', () => {
    updatePrediction();
});
