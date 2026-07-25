import express from 'express';
import { pipeline } from '@huggingface/transformers';
import { QdrantClient } from '@qdrant/js-client-rest';

const app = express();
app.use(express.json());
app.use(express.static('public'));

const PORT = process.env.PORT || 3000;
const COLLECTION_NAME = 'products';
const VECTOR_SIZE = 384; // bge-small output dimension

// 1. Connect to Qdrant Docker container
const qdrant = new QdrantClient({ url: 'http://localhost:6333' });

let extractor = null;

// Initialize Model and Qdrant Collection on startup
async function init() {
  console.log('1. Loading bge-small-en-v1.5 embedding model...');
  extractor = await pipeline('feature-extraction', 'Xenova/bge-small-en-v1.5');
  console.log('✔ Model loaded successfully.');

  console.log('2. Connecting to Qdrant...');
  const collections = await qdrant.getCollections();
  const exists = collections.collections.some(c => c.name === COLLECTION_NAME);

  if (!exists) {
    console.log(`Creating collection "${COLLECTION_NAME}"...`);
    await qdrant.createCollection(COLLECTION_NAME, {
      vectors: {
        size: VECTOR_SIZE,
        distance: 'Cosine',
      },
    });
    console.log(`✔ Collection "${COLLECTION_NAME}" created.`);
  } else {
    console.log(`✔ Collection "${COLLECTION_NAME}" already exists.`);
  }
}

// Helper: Convert text string to vector
async function getEmbedding(text) {
  const output = await extractor(text, { pooling: 'mean', normalize: true });
  return Array.from(output.data);
}

// ---------------- API ENDPOINTS ----------------

// 1. Seed Product Catalog into Qdrant
app.post('/api/seed', async (req, res) => {
  try {
    const products = [
      {
        id: 1,
        title: 'Nike Air Max Running Shoes',
        brand: 'Nike',
        category: 'Footwear',
        price: 120,
        description: 'Lightweight breathable mesh athletic shoes for daily running and workouts.'
      },
      {
        id: 2,
        title: 'Waterproof Thermal Insulated Winter Parka',
        brand: 'North Face',
        category: 'Apparel',
        price: 250,
        description: 'Heavy duty warm hooded jacket designed for extreme cold and snow conditions.'
      },
      {
        id: 3,
        title: 'Wireless Noise Canceling Headphones',
        brand: 'Sony',
        category: 'Electronics',
        price: 199,
        description: 'Over-ear Bluetooth headphones with high-fidelity acoustic sound and long battery life.'
      },
      {
        id: 4,
        title: 'Ergonomic Leather Gaming Chair',
        brand: 'Secretlab',
        category: 'Furniture',
        price: 350,
        description: 'Adjustable lumbar support desk chair for long gaming sessions and work comfort.'
      },
      {
        id: 5,
        title: 'Stainless Steel Insulated Water Bottle',
        brand: 'HydroFlask',
        category: 'Accessories',
        price: 35,
        description: 'Double-wall vacuum cold and hot drink flask for outdoor sports and hiking.'
      }
    ];

    console.log('Generating embeddings and seeding catalog...');
    const points = [];

    for (const prod of products) {
      // Build rich composite string to embed
      const textToEmbed = `Title: ${prod.title}. Category: ${prod.category}. Brand: ${prod.brand}. Description: ${prod.description}`;
      const vector = await getEmbedding(textToEmbed);

      points.push({
        id: prod.id,
        vector: vector,
        payload: prod // Store item attributes in metadata
      });
    }

    await qdrant.upsert(COLLECTION_NAME, { points });
    res.json({ message: 'Successfully seeded product catalog into Qdrant!', total: points.length });
  } catch (err) {
    console.error('Error seeding data:', err);
    res.status(500).json({ error: err.message });
  }
});

// 2. Vector Similarity Search
app.get('/api/search', async (req, res) => {
  try {
    const query = req.query.q;
    const limit = parseInt(req.query.limit) || 5;

    if (!query) {
      return res.status(400).json({ error: 'Query parameter "q" is required' });
    }

    console.log(`Searching for: "${query}"`);

    // Convert incoming search term to query vector
    const queryVector = await getEmbedding(query);

    // Perform vector search in Qdrant
    const results = await qdrant.search(COLLECTION_NAME, {
      vector: queryVector,
      limit: limit,
      with_payload: true
    });

    const formattedResults = results.map(hit => ({
      similarity: (hit.score * 100).toFixed(2) + '%',
      product: hit.payload
    }));

    res.json({
      query,
      count: formattedResults.length,
      results: formattedResults
    });
  } catch (err) {
    console.error('Error executing search:', err);
    res.status(500).json({ error: err.message });
  }
});

// Boot Server
app.listen(PORT, async () => {
  await init();
  console.log(`\n🚀 Server running on http://localhost:${PORT}`);
  console.log(`📊 Qdrant Dashboard: http://localhost:6333/dashboard\n`);
});
