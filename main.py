import os
import sys
from dotenv import load_dotenv
from google import genai
from google.genai import types
from functions.get_files_info import schema_get_files_info
from functions.get_file_content import schema_get_file_content
from functions.run_python_file import schema_run_python_file
from functions.write_file import schema_write_file
from call_function import call_function

def main():
    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    
    system_prompt = """
You are a helpful AI coding agent.
When a user asks a question or makes a request, make a function call plan. You can perform the following operations:
- List files and directories using get_files_info
- Read file contents using get_file_content  
- Execute Python files with optional arguments using run_python_file
- Write or overwrite files using write_file

All paths you provide should be relative to the working directory. You do not need to specify the working directory in your function calls as it is automatically injected for security reasons.

Always start by exploring the codebase structure if you need to understand how something works. Read relevant files to understand the implementation before providing explanations.
"""
    
    if len(sys.argv) < 2:
        print("I need a prompt!")
        sys.exit(1)
    
    prompt = sys.argv[1]
    verbose_flag = "--verbose" in sys.argv
    
    # Initialize messages with the user's prompt
    messages = [
        types.Content(role="user", parts=[types.Part(text=prompt)])
    ]
    
    # Declare available functions
    available_functions = types.Tool(
        function_declarations=[
            schema_get_files_info,
            schema_get_file_content,
            schema_run_python_file,
            schema_write_file
        ],
    )
    
    config = types.GenerateContentConfig(
        tools=[available_functions],
        system_instruction=system_prompt
    )
    
    max_iters = 20
    
    for i in range(max_iters):
        try:
            if verbose_flag:
                print(f"\n--- Iteration {i + 1} ---")
                print(f"Messages in conversation: {len(messages)}")
            
            response = client.models.generate_content(
                model="gemini-2.0-flash-001",
                contents=messages,
                config=config
            )
            
            if response is None:
                print("Error: Response is None")
                break
                
            if verbose_flag and response.usage_metadata:
                print(f"Prompt tokens: {response.usage_metadata.prompt_token_count}")
                print(f"Response tokens: {response.usage_metadata.candidates_token_count}")
            
            # Add the assistant's response to the conversation
            if response.candidates:
                for candidate in response.candidates:
                    messages.append(candidate.content)
            
            # Check if the AI wants to make function calls
            if response.function_calls:
                function_responses = []
                
                for function_call_part in response.function_calls:
                    if verbose_flag:
                        print(f" - Calling function: {function_call_part.name}")
                    
                    try:
                        # Call the function and get the result
                        result = call_function(function_call_part)
                        
                        # Create a proper FunctionResponse
                        if isinstance(result, types.FunctionResponse):
                            function_responses.append(result)
                        else:
                            # If call_function doesn't return a FunctionResponse, create one
                            function_response = types.FunctionResponse(
                                name=function_call_part.name,
                                response={"result": str(result)}
                            )
                            function_responses.append(function_response)
                            
                    except Exception as e:
                        error_response = types.FunctionResponse(
                            name=function_call_part.name,
                            response={"error": f"Function call failed: {str(e)}"}
                        )
                        function_responses.append(error_response)
                
                # Add function responses to the conversation
                if function_responses:
                    messages.append(
                        types.Content(
                            role="function", 
                            parts=[types.Part(function_response=fr) for fr in function_responses]
                        )
                    )
            
            else:
                # No function calls - this should be the final response
                if response.candidates and response.candidates[0].content.parts:
                    final_text = ""
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'text') and part.text:
                            final_text += part.text
                    
                    if final_text.strip():
                        print("Final response:")
                        print(final_text)
                        break
                    else:
                        print("No text response received")
                        break
                else:
                    print("No response candidates found")
                    break
        
        except Exception as e:
            print(f"Error during iteration {i + 1}: {str(e)}")
            if verbose_flag:
                import traceback
                traceback.print_exc()
            break
    
    else:
        print(f"Reached maximum iterations ({max_iters}) without completion")

if __name__ == "__main__":
    main()