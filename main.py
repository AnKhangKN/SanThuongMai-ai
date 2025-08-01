import sys
sys.path.append("./pylibs")

from flask import Flask, jsonify, request
from flask_cors import CORS
from pymongo import MongoClient
import pandas as pd
from bson.objectid import ObjectId
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

# MongoDB URI
MONGO_URI = "mongodb+srv://PhanKhang:nkmaUe2CCoNVHgEr@cluster0.hic0lw0.mongodb.net/SanThuongMaiHKN"

@app.route("/api/ai/recommender/<string:product_id>", methods=["GET"])
def recommend_by_id(product_id):
    client = MongoClient(MONGO_URI)
    
    try:
        limit = min(int(request.args.get("limit", 10)), 20)  # không cho lớn hơn 20
        db = client["SanThuongMaiHKN"]
        collection = db["products"]

        products = list(collection.find({}))
        if not products:
            return jsonify({"error": "Không có sản phẩm nào trong database."}), 404

        # Convert ObjectId to string for all products
        for product in products:
            product["_id"] = str(product["_id"])
            product["categoryId"] = str(product.get("categoryId", ""))

        df = pd.DataFrame(products)

        for col in ["productName", "description", "categoryId"]:
            if col not in df.columns:
                df[col] = ""
            df[col] = df[col].fillna("")

        df["combinedFeatures"] = df.apply(
            lambda row: f"{row['productName']} {row['description']} {row['categoryId']}", axis=1
        )

        tf = TfidfVectorizer()
        tf_matrix = tf.fit_transform(df["combinedFeatures"])
        cosine_sim = cosine_similarity(tf_matrix)

        index_list = df[df["_id"] == product_id].index.tolist()
        if not index_list:
            return jsonify({"error": f"Không tìm thấy sản phẩm với _id = {product_id}"}), 404
        index = index_list[0]

        similar_scores = list(enumerate(cosine_sim[index]))
        sorted_scores = sorted(similar_scores, key=lambda x: x[1], reverse=True)

        recommendations = []
        for i in range(1, min(limit, len(sorted_scores))): # Lấy 10 sản phẩm giống nhất (bỏ sản phẩm gốc)
            idx = sorted_scores[i][0]
            item = df.iloc[idx]

            recommendations.append({
                "_id": item["_id"],
                "productName": item["productName"],
                "description": item["description"],
                "categoryId": item["categoryId"],
                "image": item["images"][0] if "images" in item and isinstance(item["images"], list) and len(item["images"]) > 0 else ""
            })


        return jsonify({
            "target_id": product_id,
            "recommendations": recommendations
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

    finally:
        client.close()

if __name__ == "__main__":
    app.run(debug=True, port=5000)
