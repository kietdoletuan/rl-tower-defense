import torch
import torch.nn as nn
import config

def make_batch(boards):
    A = -1
    T = -1
    B = len(boards)

    if B == 0:
        return

    games = []
    tracks = []

    for board in boards:
        games.append(board[1])
        tracks.append(board[0])

        if len(board[2]) > T:
            T = len(board[2])
        if len(board[3]) > A:
            A = len(board[3])

    games = torch.tensor(games).unsqueeze(1)
    tracks = torch.tensor(tracks)

    towers = torch.zeros((B, T, len(config.ALLOWED) + 6))
    actions = torch.zeros((B, A, len(config.ALLOWED) + 9))

    towers_mask = torch.ones((B, T), dtype=torch.bool)
    actions_mask = torch.ones((B, A), dtype=torch.bool)

    for i, board in enumerate(boards):
        n_towers = len(board[2])

        if n_towers > 0:
            towers[i, :len(board[2])] = torch.tensor(boards[i][2])

        towers_mask[i, :len(board[2])] = False

        actions[i, :len(board[3])] = torch.tensor(boards[i][3])
        actions_mask[i, :len(board[3])] = False

    return games, towers, tracks, actions, towers_mask, actions_mask 



class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.game_linear = nn.Linear(3, 64)
        self.towers_linear = nn.Linear(len(config.ALLOWED) + 6, 64)
        self.track_linear = nn.Linear(3, 64)
        self.action_linear = nn.Linear(len(config.ALLOWED) + 9, 64)
        self.embedding = nn.Embedding(3, 64)

        self.board_transformer_1 = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0, batch_first=True)
        self.board_transformer_2 = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0, batch_first=True)

        self.cross_attention = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)
        self.layer_norm = nn.LayerNorm(64)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)) 

    def board_projection(self, game, towers, trackpoints, towers_mask):

        game_embed = self.game_linear(game) + self.embedding(torch.tensor(0))
        towers_embed = self.towers_linear(towers) + self.embedding(torch.tensor(1))
        trackpoints_embed = self.track_linear(trackpoints) + self.embedding(torch.tensor(2))

        board_embedding = torch.concat([game_embed, towers_embed, trackpoints_embed], dim=1)

        game_mask = torch.zeros((game.shape[0], 1), dtype=torch.bool)
        trackpoints_mask = torch.zeros((game.shape[0], trackpoints.shape[1]), dtype=torch.bool)

        board_mask = torch.concat([game_mask, towers_mask, trackpoints_mask], dim=1)

        return board_embedding, board_mask

    def forward(self, games, towers, tracks, actions, towers_mask, actions_mask):
        board_embed, board_mask = self.board_projection(games, towers, tracks, towers_mask)
        actions_embed = self.action_linear(actions)

        board_embed = self.board_transformer_1(src=board_embed, src_key_padding_mask = board_mask)
        board_embed = self.board_transformer_2(src=board_embed, src_key_padding_mask = board_mask)

        out, _ = self.cross_attention(query = actions_embed, key=board_embed, value=board_embed, key_padding_mask = board_mask)
        out = out + actions_embed
        out = self.layer_norm(out)

        out = self.head(out).squeeze(-1)

        return out.masked_fill(actions_mask, float('-inf'))


        
        




    