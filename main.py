# Importamos librerías necesarias
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Datos de ejemplo: características (X) y etiquetas (y)
X = [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]]
y = [0, 0, 1, 1, 1]  # Etiquetas

# Dividimos los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Creamos el clasificador Naive Bayes
model = GaussianNB()

# Entrenamos el modelo
model.fit(X_train, y_train)

# Hacemos predicciones
y_pred = model.predict(X_test)

# Evaluamos la precisión del modelo
accuracy = accuracy_score(y_test, y_pred)
print(f"Precisión del modelo: {accuracy}")

# Predicción de nuevos datos
nuevo_dato = [[3, 5]]
prediccion = model.predict(nuevo_dato)
print(f"Predicción para {nuevo_dato}: {prediccion}")
