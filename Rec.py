import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import tkinter as tk
from tkinter import Listbox, Scrollbar, Button, Label, Toplevel, Frame, OptionMenu, StringVar, Entry
import os
from PIL import Image, ImageTk

class Recommender:
    def __init__(self, movies, ratings):
        self.movies = movies.copy()
        self.movies['text'] = self.movies['genres'].fillna('') + ' ' + self.movies['description'].fillna('')
        self.movies['text'] = self.movies['text'].str.replace('|', ' ', regex=False)
        self.tfidf = TfidfVectorizer(stop_words='english', max_features=2000)
        self.tfidf_matrix = self.tfidf.fit_transform(self.movies['text'])
        
        if os.path.exists('content_sim.npy'):
            self.content_sim = np.load('content_sim.npy')
        else:
            self.content_sim = cosine_similarity(self.tfidf_matrix)
            np.save('content_sim.npy', self.content_sim)
        
        self.update_ratings(ratings)

    def update_ratings(self, new_ratings):
        self.ratings = new_ratings.copy()
        self.all_movie_ids = self.movies['show_id'].unique()
        self.pivot = self.ratings.pivot_table(index='user_id', columns='show_id', values='rating').fillna(0).reindex(columns=self.all_movie_ids, fill_value=0)
        self.item_sim = cosine_similarity(self.pivot.T)
        self.user_sim = cosine_similarity(self.pivot)

    def recommend_similar(self, movie_title, n=5):
        try:
            movie_idx = self.movies[self.movies['title'] == movie_title].index[0]
            sim_scores = sorted(enumerate(self.content_sim[movie_idx]), key=lambda x: x[1], reverse=True)[1:n+1]
            rec_indices = [i[0] for i in sim_scores]
            return self.movies.iloc[rec_indices]['title'].tolist()
        except:
            return []

    def recommend_for_user(self, user_id, n=10, alpha=0.5):
        if user_id not in self.pivot.index:
            popular = self.movies[self.ratings.groupby('show_id')['rating'].mean().sort_values(ascending=False).index[:n]]
            return popular['title'].tolist()
        user_ratings = self.pivot.loc[user_id].values
        seen = np.nonzero(user_ratings)[0]
        unseen = np.where(user_ratings == 0)[0]
        liked = np.where(user_ratings >= 4)[0]
        
        collab_scores = np.zeros(len(self.all_movie_ids))
        for i in unseen:
            sims = self.item_sim[i, seen]
            sim_sum = np.sum(np.abs(sims))
            if sim_sum > 0:
                collab_scores[i] = np.dot(sims, user_ratings[seen]) / sim_sum
        
        content_scores = np.zeros(len(self.all_movie_ids))
        if len(liked) > 0:
            content_scores[unseen] = np.mean(self.content_sim[unseen[:, None], liked], axis=1)
        
        hybrid = alpha * content_scores + (1 - alpha) * collab_scores
        
        sorted_unseen = unseen[np.argsort(hybrid[unseen])[::-1][:n]]
        return self.movies.iloc[sorted_unseen]['title'].tolist()

    def explain_recommendation(self, user_id, rec_title):
        try:
            rec_idx = self.movies[self.movies['title'] == rec_title].index[0]
            user_ratings = self.pivot.loc[user_id]
            liked = np.where(user_ratings >= 4)[0]
            rec_genres = set(self.movies.iloc[rec_idx]['genres'].split())
            reasons = []
            for l_idx in liked:
                l_genres = set(self.movies.iloc[l_idx]['genres'].split())
                common = rec_genres & l_genres
                if common:
                    reasons.append(f"because it shares {', '.join(common)} genres with '{self.movies.iloc[l_idx]['title']}' which you liked")
            
            seen = np.nonzero(user_ratings)[0]
            sims = self.item_sim[rec_idx, seen]
            sim_sum = np.sum(np.abs(sims))
            collab_score = np.dot(sims, user_ratings.iloc[seen]) / sim_sum if sim_sum > 0 else 0
            content_score = np.mean(self.content_sim[rec_idx, liked]) if len(liked) > 0 else 0
            
            if content_score > 0 and collab_score == 0:
                if not reasons:
                    reasons.append("based on similar themes and genres you enjoyed")
            elif collab_score > 0 and content_score == 0:
                reasons.append("because it is popular among users with similar viewing habits")
            elif not reasons:
                reasons.append("based on your viewing history and ratings")
            
            return f"Recommended '{rec_title}' {'; '.join(set(reasons))}."
        except:
            return ""

def load_data():
    try:
        amazon = pd.read_csv('amazon_prime_titles.csv')
        netflix = pd.read_csv('netflix_titles.csv')
        kollywood = pd.read_csv('Kollywood Movie Dataset (2011 - 2017).csv')
    except FileNotFoundError:
        movies = pd.DataFrame({
            'show_id': ['s1', 's2', 'k1', 's3'],
            'title': ['The Matrix', 'Inception', 'Aruvi', 'Squid Game'],
            'genres': ['Sci-Fi Action', 'Sci-Fi Thriller', 'Drama', 'Drama Thriller'],
            'description': ['A hacker discovers a simulated reality...', 'A thief enters dreams...', 'A woman confronts societal stereotypes...', 'A deadly game of survival...'],
            'type': ['Movie', 'Movie', 'Movie', 'TV Show']
        })
        np.random.seed(42)
        ratings = pd.DataFrame([
            {'user_id': 1, 'show_id': 's1', 'rating': 5},
            {'user_id': 1, 'show_id': 'k1', 'rating': 4}
        ])
        return movies, ratings
    
    amazon = amazon.rename(columns={'listed_in': 'genres', 'show_id': 'show_id'})
    netflix = netflix.rename(columns={'listed_in': 'genres', 'show_id': 'show_id'})
    kollywood = kollywood.rename(columns={'Genre': 'genres', 'Title': 'title', 'Plot': 'description'})
    
    kollywood['show_id'] = [f'k{i+1}' for i in range(len(kollywood))]
    kollywood['type'] = 'Movie'
    
    movies = pd.concat([
        amazon[['show_id', 'title', 'genres', 'description', 'type']],
        netflix[['show_id', 'title', 'genres', 'description', 'type']],
        kollywood[['show_id', 'title', 'genres', 'description', 'type']]
        ], ignore_index=True).head(1000)
    
    movies['genres'] = movies['genres'].fillna('')
    movies['description'] = movies['description'].fillna('')
    movies['type'] = movies['type'].fillna('Movie')
    
    np.random.seed(42)
    user_ids = range(1, 101)
    ratings = []
    for user_id in user_ids:
        sampled_movies = np.random.choice(movies['show_id'], size=min(20, len(movies)), replace=False)
        for movie_id in sampled_movies:
            ratings.append({'user_id': user_id, 'show_id': movie_id, 'rating': np.random.randint(1, 6)})
    ratings = pd.DataFrame(ratings)
    
    return movies, ratings

class MovieGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Movie Recommendation System")
        self.root.geometry("600x400")
        
        # Load and set background image
        self.bg_image = Image.open("background.jpg")  # Ensure the image is saved as 'background.jpg'
        self.bg_image = self.bg_image.resize((600, 400), Image.Resampling.LANCZOS)
        self.bg_photo = ImageTk.PhotoImage(self.bg_image)
        self.bg_label = Label(root, image=self.bg_photo)
        self.bg_label.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Overlay frame with semi-transparent background
        self.overlay_frame = Frame(root, bg="#E6F3FA", bd=0)
        self.overlay_frame.place(x=0, y=0, relwidth=1, relheight=1)
        
        self.movies, self.ratings = load_data()
        self.rec = Recommender(self.movies, self.ratings)
        self.user_id = 1
        self.user_likes = set(self.ratings[(self.ratings['user_id'] == self.user_id) & (self.ratings['rating'] == 5)]['show_id'])
        
        # Search bar
        self.search_var = StringVar()
        self.search_entry = Entry(self.overlay_frame, textvariable=self.search_var, font=("Arial", 12), bg="white", fg="black", insertbackground="black", relief="solid", borderwidth=1)
        self.search_entry.pack(pady=5)
        self.search_var.trace("w", self.update_listbox)
        
        # Clear search button
        self.clear_button = Button(self.overlay_frame, text="Clear Search", command=lambda: self.search_var.set(""), bg="#4A90E2", fg="black", font=("Arial", 12))
        self.clear_button.pack(pady=5)
        
        # Genre selection
        self.genres = ['All'] + sorted(set('|'.join(self.movies['genres']).split('|')) - {''})
        self.genre_var = StringVar(value="All")
        self.genre_menu = OptionMenu(self.overlay_frame, self.genre_var, *self.genres, command=self.update_listbox)
        self.genre_menu.configure(bg="black", font=("Arial", 12))
        self.genre_menu.pack(pady=5)
        
        # Feedback label
        self.feedback_label = Label(self.overlay_frame, text="", font=("Arial", 12), bg="#E6F3FA", fg="black")
        self.feedback_label.pack()
        
        # Movies frame
        self.movies_frame = tk.Frame(self.overlay_frame, bg="#E6F3FA")
        self.movies_frame.pack(fill=tk.BOTH, expand=True)
        
        self.scrollbar = Scrollbar(self.movies_frame, bg="#E6F3FA")
        self.scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.listbox = Listbox(self.movies_frame, yscrollcommand=self.scrollbar.set, width=75, height=20, font=("Arial", 16), bg="white", fg="black", selectbackground="#4A90E2")
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.scrollbar.config(command=self.listbox.yview)
        
        self.listbox.bind('<Double-1>', self.toggle_like)
        
        # Show Liked Movies button
        self.liked_button = Button(self.overlay_frame, text="Show Liked Movies", command=self.show_liked_movies, bg="#4A90E2", fg="black", font=("Arial", 12))
        self.liked_button.pack(pady=5)
        
        self.rec_button = Button(self.overlay_frame, text="Get Recommendations", command=self.show_recommendations, bg="#4A90E2", fg="black", font=("Arial", 12))
        self.rec_button.pack(pady=5)
        
        self.update_listbox()
    
    def update_listbox(self, *args):
        self.feedback_label.config(text="Loading...")
        self.current_genre = self.genre_var.get()
        search_term = self.search_var.get().lower()
        self.listbox.delete(0, tk.END)
        
        filtered_movies = self.movies
        if self.current_genre != "All":
            filtered_movies = filtered_movies[filtered_movies['genres'].str.contains(self.current_genre, case=False, na=False)]
        if search_term:
            filtered_movies = filtered_movies[filtered_movies['title'].str.lower().str.contains(search_term, na=False)]
        
        for idx, row in filtered_movies.iterrows():
            star = "★" if row['show_id'] in self.user_likes else "☆"
            display_text = f"{star} {row['title']} ({row['type']})"
            self.listbox.insert(tk.END, display_text)
            self.listbox.itemconfig(idx, bg="#F5F5F5" if idx % 2 else "white")
        
        self.feedback_label.config(text="")
    
    def toggle_like(self, event=None, show_id=None, title=None, from_rec=False, from_liked=False):
        if show_id is None:
            selected = self.listbox.curselection()
            if not selected:
                return
            selected_text = self.listbox.get(selected[0])
            title = selected_text.split(' ', 1)[1].rsplit(' (', 1)[0]
            show_id = self.movies[self.movies['title'] == title]['show_id'].iloc[0]
        
        if show_id in self.user_likes:
            self.user_likes.remove(show_id)
            self.ratings = self.ratings[~((self.ratings['user_id'] == self.user_id) & (self.ratings['show_id'] == show_id))]
            self.feedback_label.config(text=f"Unliked: {title}")
        else:
            self.user_likes.add(show_id)
            new_rating = pd.DataFrame({'user_id': [self.user_id], 'show_id': [show_id], 'rating': [5]})
            self.ratings = pd.concat([self.ratings, new_rating], ignore_index=True)
            self.feedback_label.config(text=f"Liked: {title}")
        
        self.rec.update_ratings(self.ratings)
        self.update_listbox()
        if from_rec:
            return True
        if from_liked:
            return True
    
    def unlike_from_liked(self, event, liked_popup):
        selected = event.widget.curselection()
        if not selected:
            return
        selected_text = event.widget.get(selected[0])
        title = selected_text.split(' ', 1)[1].rsplit(' (', 1)[0]
        show_id = self.movies[self.movies['title'] == title]['show_id'].iloc[0]
        
        if show_id in self.user_likes:
            self.toggle_like(None, show_id=show_id, title=title, from_liked=True)
            liked_popup.destroy()
            self.show_liked_movies()
    
    def show_liked_movies(self):
        liked_popup = Toplevel(self.root)
        liked_popup.title("Liked Movies")
        liked_popup.geometry("600x400")
        liked_popup.configure(bg="#E6F3FA")
        
        liked_frame = Frame(liked_popup, bg="#E6F3FA")
        liked_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = Scrollbar(liked_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        liked_listbox = Listbox(liked_frame, yscrollcommand=scrollbar.set, width=50, height=15, font=("Arial", 12), bg="white", fg="black", selectbackground="#4A90E2")
        liked_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=liked_listbox.yview)
        
        liked_listbox.bind('<Double-1>', lambda event: self.unlike_from_liked(event, liked_popup))
        
        liked_movies = self.movies[self.movies['show_id'].isin(self.user_likes)]
        if liked_movies.empty:
            liked_listbox.insert(tk.END, "No liked movies")
            liked_listbox.itemconfig(0, bg="white")
            return
        
        listbox_idx = 0
        for _, row in liked_movies.iterrows():
            display_text = f"★ {row['title']} ({row['type']})"
            liked_listbox.insert(tk.END, display_text)
            liked_listbox.itemconfig(listbox_idx, bg="#F5F5F5" if listbox_idx % 2 else "white")
            listbox_idx += 1
    
    def show_recommendations(self):
        recs = self.rec.recommend_for_user(self.user_id, n=10)
        popup = Toplevel(self.root)
        popup.title("Recommendations")
        popup.geometry("1100x500")
        popup.configure(bg="#F0F0F0")
        
        rec_frame = Frame(popup, bg="#F0F0F0")
        rec_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        for idx, rec_title in enumerate(recs):
            row = idx // 5
            col = idx % 5
            exp = self.rec.explain_recommendation(self.user_id, rec_title)
            
            box = Frame(rec_frame, borderwidth=2, relief="groove", width=200, height=120, bg="#FFF9C4")
            box.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            box.grid_propagate(False)
            
            title_label = Label(box, text=f"{rec_title} ({self.movies[self.movies['title'] == rec_title]['type'].iloc[0]})", 
                              font=("Arial", 28), wraplength=160, bg="#FFF9C4", fg="#2E6DB4")
            title_label.pack(pady=5)
            
            exp_label = Label(box, text=exp, font=("Arial", 16), wraplength=160, justify="left", bg="#FFF9C4", fg="black")
            exp_label.pack()
            
            star = "★" if self.movies[self.movies['title'] == rec_title]['show_id'].iloc[0] in self.user_likes else "☆"
            star_button = Button(box, text=star, font=("Arial", 14), bg="#FFD700", fg="black", activebackground="#FFA500",
                                command=lambda sid=self.movies[self.movies['title'] == rec_title]['show_id'].iloc[0], t=rec_title: self.toggle_like(None, sid, t, from_rec=True) and popup.destroy() or self.show_recommendations())
            star_button.pack(side=tk.RIGHT, padx=5)
        
        for i in range(2):
            rec_frame.grid_rowconfigure(i, weight=1)
        for i in range(5):
            rec_frame.grid_columnconfigure(i, weight=1)

if __name__ == "__main__":
    root = tk.Tk()
    app = MovieGUI(root)
    root.mainloop()
