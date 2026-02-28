document.getElementById("decisionForm").addEventListener("submit", async function(e) {
    e.preventDefault();

    const data = {
        resource_margin: parseFloat(document.getElementById("resource_margin").value),
        dependency_depth: parseInt(document.getElementById("dependency_depth").value),
        volatility_exposure: parseFloat(document.getElementById("volatility_exposure").value),
        timeline_compression: parseFloat(document.getElementById("timeline_compression").value),
        slack_ratio: parseFloat(document.getElementById("slack_ratio").value),
        risk_concentration: parseFloat(document.getElementById("risk_concentration").value),
        uncertainty_index: parseFloat(document.getElementById("uncertainty_index").value),
        stress_sensitivity: parseFloat(document.getElementById("stress_sensitivity").value)
    };

    const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(data)
    });

    const result = await response.json();

    document.getElementById("result").innerText =
        "Collapse Probability: " + result.collapse_probability +
        " | Risk Level: " + result.risk_level;
});