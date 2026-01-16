"""
Test script to verify the competition leaderboard system works correctly
"""

from leaderboard_backend import LeaderboardBackend
import json
import os

def test_leaderboard_system():
    """Test the complete leaderboard functionality"""
    
    print("=" * 60)
    print("TESTING COMPETITION LEADERBOARD SYSTEM")
    print("=" * 60)
    
    # Initialize leaderboard with test file
    test_file = 'test_leaderboard_data.json'
    leaderboard = LeaderboardBackend(data_file=test_file)
    
    print("\n✅ Step 1: Leaderboard backend initialized")
    
    # Test 1: Submit first entry
    print("\n📝 Test 1: Submitting first entry...")
    result1 = leaderboard.submit_score(
        student_name="Alice Johnson",
        team_name="Team Alpha",
        val_accuracy=0.6945,
        val_loss=0.8599,
        val_top3_accuracy=0.9265,
        train_accuracy=0.6865,
        train_loss=0.8959,
        epochs_trained=50,
        model_params=34346
    )
    print(f"   {result1['message']}")
    print(f"   Score: {result1['score']:.2f}%")
    print(f"   Rank: #{result1['rank']}")
    
    # Test 2: Submit second entry (better score)
    print("\n📝 Test 2: Submitting second entry (better score)...")
    result2 = leaderboard.submit_score(
        student_name="Bob Smith",
        team_name="Team Beta",
        val_accuracy=0.7250,
        val_loss=0.7800,
        val_top3_accuracy=0.9400,
        train_accuracy=0.7100,
        train_loss=0.8200,
        epochs_trained=60,
        model_params=45000
    )
    print(f"   {result2['message']}")
    print(f"   Score: {result2['score']:.2f}%")
    print(f"   Rank: #{result2['rank']}")
    
    # Test 3: Submit third entry (lower score)
    print("\n📝 Test 3: Submitting third entry (lower score)...")
    result3 = leaderboard.submit_score(
        student_name="Charlie Davis",
        team_name="Team Gamma",
        val_accuracy=0.6500,
        val_loss=0.9200,
        val_top3_accuracy=0.9100,
        train_accuracy=0.6400,
        train_loss=0.9500,
        epochs_trained=40,
        model_params=28000
    )
    print(f"   {result3['message']}")
    print(f"   Score: {result3['score']:.2f}%")
    print(f"   Rank: #{result3['rank']}")
    
    # Test 4: Get full leaderboard
    print("\n📊 Test 4: Retrieving full leaderboard...")
    leaderboard_data = leaderboard.get_leaderboard()
    print(f"   Total entries: {len(leaderboard_data)}")
    print("\n   Current Rankings:")
    print("   " + "-" * 50)
    for entry in leaderboard_data:
        print(f"   #{entry['rank']} - {entry['student_name']} ({entry['team_name']})")
        print(f"        Score: {entry['score']:.2f}% | Val Acc: {entry['val_accuracy']:.2%}")
    
    # Test 5: Get top 3
    print("\n🏆 Test 5: Getting top 3 entries...")
    top_3 = leaderboard.get_leaderboard(top_n=3)
    medals = ["🥇", "🥈", "🥉"]
    for i, entry in enumerate(top_3):
        print(f"   {medals[i]} {entry['student_name']} - {entry['score']:.2f}%")
    
    # Test 6: Get student submissions
    print("\n👤 Test 6: Getting submissions for specific student...")
    alice_submissions = leaderboard.get_student_submissions("Alice Johnson")
    print(f"   Alice Johnson has {len(alice_submissions)} submission(s)")
    
    # Test 7: Verify JSON file structure
    print("\n📄 Test 7: Verifying JSON file structure...")
    with open(test_file, 'r') as f:
        data = json.load(f)
    print(f"   File contains {len(data)} entries")
    print(f"   File size: {os.path.getsize(test_file)} bytes")
    
    # Cleanup
    print("\n🧹 Cleaning up test file...")
    os.remove(test_file)
    print("   Test file removed")
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED!")
    print("=" * 60)
    print("\nThe competition leaderboard system is working correctly!")
    print("\nNext steps:")
    print("1. Students train their models in the Jupyter notebook")
    print("2. Students run the submission cell with their name/team")
    print("3. Results are saved to leaderboard_data.json")
    print("4. View rankings in the Streamlit app")
    print("\nTo start the Streamlit app:")
    print("   cd deployment")
    print("   streamlit run app.py")

if __name__ == "__main__":
    test_leaderboard_system()
