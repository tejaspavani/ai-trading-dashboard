import streamlit as st

st.title("Secrets Configuration Test")

st.write("Attempting to read the API key from `.streamlit/secrets.toml`...")

try:
    # Check if the secrets dictionary exists and if the key is in it
    if hasattr(st, 'secrets') and "NEWS_API_KEY" in st.secrets and st.secrets["NEWS_API_KEY"] != "":
        key = st.secrets["NEWS_API_KEY"]
        st.success("✅ Success! Your secrets file was loaded correctly.")
        st.write(f"Found API Key starting with: `{key[:4]}...`")
    else:
        st.error("❌ Error: 'NEWS_API_KEY' was not found or is empty in your secrets file.")
        st.write("Please check the following:")
        st.markdown("""
            1.  Is there a folder named `.streamlit` in your project directory?
            2.  Inside `.streamlit`, is there a file named `secrets.toml`?
            3.  Is the content of `secrets.toml` exactly this (with your real key):
                ```toml
                NEWS_API_KEY = "your_key_here"
                ```
        """)

except Exception as e:
    st.error(f"An unexpected error occurred: {e}")