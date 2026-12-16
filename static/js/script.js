
document.addEventListener("DOMContentLoaded", () => {
    const form = document.getElementById("predictionForm");

    if (!form) {
        console.error("Form prediction tidak ditemukan.");
        return;
    }

    form.addEventListener("submit", async (event) => {
        event.preventDefault();

        const submitButton = form.querySelector(
            'button[type="submit"]'
        );

        const resultContainer =
            document.getElementById("result");

        const formData = new FormData(form);

        try {
            if (submitButton) {
                submitButton.disabled = true;
                submitButton.textContent = "Memproses...";
            }

            if (resultContainer) {
                resultContainer.textContent = "Sedang memproses gambar...";
            }

            const response = await fetch("/predict", {
                method: "POST",
                body: formData
            });

            // Baca respons sebagai teks terlebih dahulu.
            const responseText = await response.text();

            let data;

            // Pastikan respons benar-benar JSON.
            try {
                data = JSON.parse(responseText);
            } catch (error) {
                throw new Error(
                    "Server tidak mengirim JSON.\n" +
                    "HTTP Status: " + response.status + "\n" +
                    "Respons server: " +
                    responseText.substring(0, 500)
                );
            }

            // Periksa status respons.
            if (!response.ok) {
                throw new Error(
                    data.error || "Terjadi kesalahan pada server."
                );
            }

            // Tampilkan hasil prediksi.
            if (data.mode === "multispektral") {
                renderMulti(data);
            } else {
                renderResult(data);
            }

        } catch (error) {
            console.error("Prediction Error:", error);

            alert(error.message);

            if (resultContainer) {
                resultContainer.textContent =
                    "Prediksi gagal: " + error.message;
            }

        } finally {
            if (submitButton) {
                submitButton.disabled = false;
                submitButton.textContent = "Prediksi";
            }
        }
    });
});
