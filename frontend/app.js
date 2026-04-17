const API_BASE_URL = 'http://127.0.0.1:8000';

const TEAMS = [
    "Chennai Super Kings", "Mumbai Indians", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Delhi Capitals", "Rajasthan Royals",
    "Sunrisers Hyderabad", "Punjab Kings", "Lucknow Super Giants", "Gujarat Titans"
];

const VENUES = [
    "Ahmedabad", "Arun Jaitley Stadium", "Bangalore", "Brabourne Stadium",
    "Chennai", "Delhi", "Dharamsala", "DY Patil", "Eden Gardens", "Ekana Cricket Stadium",
    "Guwahati", "Hyderabad", "Jaipur", "Kolkata", "Lucknow", "M Chinnaswamy",
    "MA Chidambaram", "Mohali", "Narendra Modi Stadium", "Rajiv Gandhi",
    "Sawai Mansingh", "Wankhede Stadium"
];

const team1Select = document.getElementById('team1');
const team2Select = document.getElementById('team2');
const venueSelect = document.getElementById('venue');
const tossSelect = document.getElementById('toss_winner');
const form = document.getElementById('prediction-form');

const btnText = document.querySelector('.btn-text');
const btnLoader = document.getElementById('btn-loader');
const resultContainer = document.getElementById('result-container');

function populateDropdown(selectElement, options) {
    options.sort().forEach(option => {
        const el = document.createElement('option');
        el.value = option;
        el.textContent = option;
        selectElement.appendChild(el);
    });
}

// Ensure toss options are synced with selected teams
function updateTossOptions() {
    tossSelect.innerHTML = '<option value="" disabled selected>Select Toss Winner</option>';
    if (team1Select.value) {
        const t1 = document.createElement('option');
        t1.value = team1Select.value;
        t1.textContent = team1Select.value;
        tossSelect.appendChild(t1);
    }
    if (team2Select.value) {
        const t2 = document.createElement('option');
        t2.value = team2Select.value;
        t2.textContent = team2Select.value;
        tossSelect.appendChild(t2);
    }
}

// Initial Population
populateDropdown(team1Select, TEAMS);
populateDropdown(team2Select, TEAMS);
populateDropdown(venueSelect, VENUES);

team1Select.addEventListener('change', updateTossOptions);
team2Select.addEventListener('change', updateTossOptions);

// Form Submit
form.addEventListener('submit', async(e) => {
    e.preventDefault();

    // UI Loading state
    btnText.classList.add('hidden');
    btnLoader.classList.remove('hidden');
    resultContainer.classList.add('hidden');

    const payload = {
        team1: team1Select.value,
        team2: team2Select.value,
        venue: venueSelect.value,
        toss_winner: tossSelect.value
    };

    try {
        const response = await fetch(`${API_BASE_URL}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const data = await response.json();

        // Populate display
        document.getElementById('res-winner').textContent = data.predicted_winner;
        document.getElementById('res-score').textContent = data.projected_score;
        document.getElementById('res-team1').textContent = getInitials(payload.team1);
        document.getElementById('res-team2').textContent = getInitials(payload.team2);

        // Probability formatting
        const winnerProb = data.predicted_winner === payload.team1 ? data.team1_prob : data.team2_prob;
        const probPercent = (winnerProb * 100).toFixed(1);
        document.getElementById('res-prob').textContent = `${probPercent}% confidence`;
        document.getElementById('win-prob-bar').style.width = `${probPercent}%`;

        // Show result panel
        resultContainer.classList.remove('hidden');

        // Smooth scroll
        setTimeout(() => {
            resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }, 100);

    } catch (err) {
        alert("Failed to fetch prediction: " + err.message);
    } finally {
        // Stop loading state
        btnText.classList.remove('hidden');
        btnLoader.classList.add('hidden');
    }
});

function getInitials(teamName) {
    return teamName.split(' ').map(w => w[0]).join('');
}